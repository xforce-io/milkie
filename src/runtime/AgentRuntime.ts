import { v4 as uuidv4 } from 'uuid'
import { createHash } from 'crypto'
import type { AgentConfig, BuiltinToolName, FSMState } from '../types/agent.js'
import type {
  AgentResult,
  ArtifactRef,
  ContextProjection,
  DeliverableSpec,
  RunControlOptions,
  StopReason,
} from '../types/common.js'
import { MaxIterationsError } from '../types/common.js'
import {
  computePartial,
  matchArtifacts,
  resolveEffectiveDeliverables,
  type ProducedRecord,
} from './deliverables.js'
import {
  CONTROL_TOOL_NAMES,
  resolveControlToolCall,
  TOOL_EXECUTION_ERROR,
} from './toolProtocol.js'
import type { IStateStore, AgentCheckpoint, ChildAgentRecord } from '../types/store.js'
import type { ITrajectoryRecorder, Span } from '../types/trajectory.js'
import type { ToolDefinition, ToolContext, ToolCall, ToolResult, ToolResultStrategy } from '../types/tool.js'
import { applyShape, serializeOutput } from './toolResultStrategy.js'
import type { MessageContent, JSONValue } from '../types/common.js'
import { FSMEngine } from '../fsm/FSMEngine.js'
import { RunLifecycle } from './RunLifecycle.js'
import type { RunLifecycleState } from './RunLifecycle.js'
import { CHECKPOINT_SCHEMA_VERSION, readCheckpointLifecycle } from './checkpointSchema.js'
import { ContextRegions } from '../context/ContextRegions.js'
import { assemble, type AssembleScope } from '../context/assemble.js'
import { applyContextBudget, ContextBudgetError, type ContextBudgetReport } from '../context/budget.js'
import {
  makeHeaderRegion,
  makeSkillRegion,
  makeCurrentTurnRegion,
  currentTurnInput,
  makeTurnContextRegion,
  makeSessionContextRegion,
  makeScratchpadAssistantRegion,
  makeScratchpadToolResultRegion,
  makeStateInstructionsRegion,
  makeWmRegion,
  makeToolSchemaRegion,
  runInterTurnEngine,
  rehydrateSnapshot,
} from '../context/lifecycleEngine.js'
import {
  IOControlError,
  LlmInvocationError,
  type AgentErrorEnvelope,
  type ContextBudgetErrorEnvelope,
  type ModelEvent,
  type ModelRequest,
  type ToolSchema,
} from '../types/model.js'
import { ToolRegistry } from '../tools/ToolRegistry.js'
import { WorkingMemory } from '../store/WorkingMemory.js'
import { AgentFactory, type AgentSpawnOptions } from './AgentFactory.js'
import {
  resolveIOInvocationControl,
  waitWithIOInvocationControl,
  type IIOPort,
  type ResolvedIOInvocationControl,
} from './IOPort.js'
import {
  resolveEffectiveBuiltinTools,
  selectBuiltinToolDefinitions,
} from '../tools/builtinTools.js'
import { RunControl, runControlErrorEnvelope } from './RunControl.js'
import type { InMemoryRecorder } from '../trajectory/InMemoryRecorder.js'
import type { ITraceObjectStore } from '../trace/TraceObjectStore.js'
import { canonicalize, contentAddressForCanonicalBytes } from '../trace/hash.js'
import type { CausalCursor } from '../trace/CausalCursor.js'
import { completedPayload } from './resultEnvelope.js'
import type { Region } from '../context/Region.js'
import type { SkillLifecyclePayload, AgentRunStartedPayload, AgentRunCompletedPayload, LineageBuffer, ObjectType } from '../trace/types.js'
import { modelErrorEnvelope } from '../gateway/ModelGatewayError.js'
import { isCrashSafeEventStore } from '../trace/EventStore.js'
import { checkpointFromEvents } from '../trace/diagnostics/checkpointFromEvents.js'
import { sessionError } from './SessionCoordinator.js'
import { nativeSession, SessionRun, sessionCoordinator } from './SessionRun.js'

export type MakeChildPort = (
  childRunId:  string,
  childConfig: AgentConfig,
  start:       AgentRunStartedPayload,
  eventIds?:   SessionRun['eventIds'],
) => Promise<{ port: IIOPort; finish: (c: AgentRunCompletedPayload) => Promise<void>; cursor?: CausalCursor }>

export interface AgentRuntimeOptions {
  config:            AgentConfig
  goal:              string
  input:             string
  contextId?:        string
  agentRunId?:       string  // if provided, use this (allows caller to correlate with recorder meta)
  parentId?:         string
  /** #189 D1: previous run of this session, for self-explain window. */
  previousRunId?:    string
  /** #82: per-turn variables injected into the volatile turn-context region (message
   *  section, after history, before current-turn). Not persisted; this turn only. */
  variables?:        Record<string, JSONValue>
  /** #83: persistent session variables (read from store by Milkie.invoke), rendered
   *  into the session-stable session-context region. turn `variables` override same keys. */
  sessionVariables?: Record<string, JSONValue>
  /** #146: delivered external run projections, rendered read-only for this turn. */
  externalProjections?: ContextProjection[]
  stateStore:        IStateStore
  recorder:          ITrajectoryRecorder
  ioPort:            IIOPort
  /**
   * #80: optional sink for streamed `ModelEvent`s from the main LLM call.
   * When provided, the main conversation loop's invokeLLM streams and forwards
   * each event (token / tool-call deltas) here. When omitted, the LLM call runs
   * in non-streaming (complete) mode and this is never invoked.
   */
  onModelEvent?:     (e: ModelEvent) => void
  /**
   * Optional event store for emitting region.added / region.removed /
   * context.boundary.applied events into the live trace stream (so HTML
   * report / web UI can see them). Pass only in recording paths
   * (Milkie.invoke / continueTurn). Replay must NOT pass this — otherwise
   * region events get re-written on top of the existing run JSONL.
   */
  eventStore?:       import('../trace/EventStore.js').IEventStore
  traceObjectStore?: ITraceObjectStore
  extraTools?:       ToolDefinition[]
  subAgentConfigs?:  Map<string, AgentConfig>  // agentId → config, for spawning
  childRecorderFactory?: (config: AgentConfig, contextId: string, traceId: string) => ITrajectoryRecorder
  makeChildPort?: MakeChildPort
  /**
   * #235: parent run's effective built-in allowlist. Child runs intersect their
   * own policy with this set and cannot widen it.
   */
  parentBuiltinTools?: readonly BuiltinToolName[]
  /** #237: run-level deadline / cancel options from AgentInvokeRequest.control. */
  control?: RunControlOptions
  /** #247: true when invoke included the `deliverables` key (even if []). */
  invokeDeliverablesSpecified?: boolean
  invokeDeliverables?: DeliverableSpec[]
  /**
   * #237: parent RunControl. Child inherits cancel and the earlier deadline.
   * Prefer over control.parent-less deadline when spawning.
   */
  parentRunControl?: RunControl
  /** #30: per-run causal cursor shared with this run's RecordingIOPort, so fsm.transition
   *  can stamp causedBy = the last llm/tool event id. Omit → no fsm.transition causedBy. */
  causalCursor?: CausalCursor
  /** SPIKE(#73): recorded WM snapshots (one per tool call, in order) for replay.
   *  Present → replay-restore mode: after each tool call, restore WM from the next
   *  snapshot instead of trusting the (non-re-run) handler. Absent → record mode. */
  replayWmSnapshots?: unknown[]
  /** #257: recorded budget decisions replay request projection and pre-I/O rejection in order. */
  replayContextBudgetDecisions?: ContextBudgetReplayDecision[]
  /** @internal */
  [nativeSession]?: { run?: SessionRun; parent?: SessionRun; replay?: boolean }
}

export type ContextBudgetReplayDecision =
  | { readonly kind: 'applied'; readonly report: ContextBudgetReport }
  | { readonly kind: 'rejected'; readonly error: ContextBudgetErrorEnvelope }

type SkillLoadRequest = {
  name:         string
  instructions: string
  scope:        'turn' | 'session'
  lifecycle:    SkillLifecyclePayload
}

export class AgentRuntime {
  private readonly config:           AgentConfig
  private readonly goal:             string
  private readonly variables?:       Record<string, JSONValue>  // #82: per-turn injected vars
  private readonly sessionVariables?: Record<string, JSONValue>  // #83: persistent session vars
  private readonly externalProjections?: ContextProjection[]  // #146: read-side delivered projections
  readonly contextId:        string
  private readonly agentRunId:       string
  private readonly parentId?:        string
  private readonly stateStore:       IStateStore
  private readonly recorder:         ITrajectoryRecorder
  private readonly ioPort:           IIOPort
  private readonly onModelEvent?:    (e: ModelEvent) => void  // #80
  private readonly eventStore?:      import('../trace/EventStore.js').IEventStore
  private readonly traceObjectStore?: ITraceObjectStore
  private readonly replayWmSnapshots?: unknown[]  // SPIKE(#73)
  private readonly replayContextBudgetDecisions?: ContextBudgetReplayDecision[]
  /** #113 P1/P2: per-run registry of objectIds. `promoted=true` once an
   *  object.created event has been emitted for it (eager createObject, or a
   *  cite that promoted a lazily-registered grep candidate). Lets cite fail-fast
   *  on unknown ids, P2 emit candidates only when cited, and promote idempotently.
   *  Record-only: replay doesn't run handlers. */
  private readonly mintedObjects = new Map<string, { type: ObjectType; meta?: Record<string, unknown>; promoted: boolean; producerEventId?: string }>()
  private readonly subAgentConfigs?: Map<string, AgentConfig>
  private readonly childRecorderFactory?: (config: AgentConfig, contextId: string, traceId: string) => ITrajectoryRecorder
  private readonly makeChildPort?: MakeChildPort
  private readonly extraTools:      ToolDefinition[]
  private readonly causalCursor?:   CausalCursor
  private readonly previousRunId?:  string
  private readonly maxToolCalls?: number
  private toolCallsUsed: number = 0
  /** #235: effective built-in names after parent ∩ child policy. */
  private readonly effectiveBuiltinTools: BuiltinToolName[]
  /** #237: per-run cooperative cancel / deadline controller. */
  private runControl: RunControl | undefined
  /**
   * #228/#237: stable resolved IO control snapshot for this run (signal+deadline).
   * Object identity is preserved across parent LLM/tool calls within the run.
   * Adjudicated `reason` is NOT stored here — final gates read it from RunControl.
   */
  private ioControl: ResolvedIOInvocationControl | undefined
  private readonly controlOpts?: RunControlOptions
  private readonly parentRunControl?: RunControl

  private readonly fsm:         FSMEngine
  // #175 切片 1.2a：下层运行生命周期状态机（per-run，run() 开头重置）。
  // 渐进接线期：lifecycle 是 run 最终状态的权威；业务 FSM 转移暂时并存（切片 2 删）。
  private lifecycle:            RunLifecycle = new RunLifecycle()
  private readonly regions:     ContextRegions
  private readonly registry:    ToolRegistry
  private readonly memory:      WorkingMemory
  private readonly factory:     AgentFactory

  private sessionRun?: SessionRun
  private admittedRun?: SessionRun
  private readonly parentSessionRun?: SessionRun
  private readonly replay: boolean
  private pendingSkillLoads: Array<SkillLoadRequest> = []
  private loadedSkills: Map<string, SkillLifecyclePayload> = new Map()
  private pendingTraceWrites: Promise<unknown>[] = []
  private traceWriteChain: Promise<unknown> = Promise.resolve()
  private initialRegionsEmitted = false
  private needsResumeCrystallization = false
  private childRecords: Map<string, ChildAgentRecord> = new Map()
  private rootSpan!:     Span
  private turnNumber:    number = 0
  private lastTextOutput: string = ''
  private lastCheckpointId?: string
  private readonly producedRecords: ProducedRecord[] = []
  private extraStopCodes: string[] = []
  private readonly effectiveContract: DeliverableSpec[] | null
  /** #30: id of the in-flight context.boundary.applied event; region.added emitted inside
   *  crystallization reads it for causedBy. Unset outside the crystallization window so
   *  agent-set region deltas (e.g. header) get no causedBy. */
  private pendingBoundaryId?: string
  /** #164: bare user input for the current turn — no "Goal:" prefix, stable across tool-loop iterations. */
  private currentTurnRaw?: string

  constructor(opts: AgentRuntimeOptions) {
    this.ioPort          = opts.ioPort
    this.onModelEvent    = opts.onModelEvent
    this.config          = opts.config
    this.goal            = opts.goal
    this.variables       = opts.variables
    this.sessionVariables = opts.sessionVariables
    this.externalProjections = opts.externalProjections
    this.contextId       = opts.contextId ?? this.ioPort.uuid()
    this.agentRunId      = opts.agentRunId ?? this.ioPort.uuid()
    this.parentId        = opts.parentId
    this.previousRunId   = opts.previousRunId
    this.stateStore      = opts.stateStore
    this.recorder        = opts.recorder
    this.eventStore      = opts.eventStore
    this.admittedRun     = opts[nativeSession]?.run
    this.parentSessionRun = opts[nativeSession]?.parent
    this.replay          = opts[nativeSession]?.replay === true
    this.replayWmSnapshots = opts.replayWmSnapshots
    this.replayContextBudgetDecisions = opts.replayContextBudgetDecisions
    this.traceObjectStore = opts.traceObjectStore
    this.subAgentConfigs = opts.subAgentConfigs
    this.childRecorderFactory = opts.childRecorderFactory
    this.makeChildPort   = opts.makeChildPort
    this.extraTools      = opts.extraTools ?? []
    this.causalCursor    = opts.causalCursor
    this.maxToolCalls    = opts.config.fsm.max_tool_calls
    this.controlOpts     = opts.control
    this.parentRunControl = opts.parentRunControl
    // #235: resolve effective allowlist before registerTools so schema+dispatch share one set.
    this.effectiveBuiltinTools = resolveEffectiveBuiltinTools(
      opts.config,
      opts.parentBuiltinTools,
    )
    this.effectiveContract = resolveEffectiveDeliverables(
      opts.config.deliverables,
      opts.invokeDeliverablesSpecified === true,
      opts.invokeDeliverables,
    )

    this.fsm     = new FSMEngine(opts.config.fsm)
    this.memory  = new WorkingMemory()
    this.regions = new ContextRegions(
      () => this.ioPort.now(),
      { onChange: (delta) => this.emitRegionDelta(delta, 'agent-set') },
    )
    this.regions.set('header', makeHeaderRegion(opts.config.systemPrompt))
    this.registry    = new ToolRegistry()

    this.factory = new AgentFactory(async (spawnOpts: AgentSpawnOptions) => {
      const child = new AgentRuntime({
        ...spawnOpts,
        parentId:             this.agentRunId,
        childRecorderFactory: this.childRecorderFactory,
        eventStore:           this.eventStore,
        makeChildPort:        this.makeChildPort,
        parentBuiltinTools:   this.effectiveBuiltinTools,
        parentRunControl:     spawnOpts.parentRunControl ?? this.runControl,
        [nativeSession]:       { ...spawnOpts[nativeSession], parent: this.sessionRun, replay: this.replay },
        // Child RunControlOptions (deadline/signal) inherit caller/parent opts;
        // never pass the resolved IO snapshot here — that is signal-only and
        // would drop deadlineAt from the child's RunControl.create input.
        // parentRunControl still enforces the earlier parent boundary.
        control:              spawnOpts.control ?? this.controlOpts,
      })
      return child.run(spawnOpts.input)
    })

    this.registerTools(opts.extraTools ?? [])
  }

  private registerTools(extraTools: ToolDefinition[]): void {
    // #235: only register built-ins present in the effective allowlist.
    for (const tool of selectBuiltinToolDefinitions(this.effectiveBuiltinTools)) {
      this.registry.register(tool)
    }
    for (const tool of extraTools)     this.registry.register(tool)
    for (const [agentId] of Object.entries(this.config.subAgents ?? {})) {
      this.registry.register(this.makeSubAgentTool(agentId))
    }
  }

  /** #235: effective built-in names for this run (parent ∩ config). */
  getEffectiveBuiltinTools(): readonly BuiltinToolName[] {
    return this.effectiveBuiltinTools
  }

  private makeSubAgentTool(agentId: string): ToolDefinition {
    return {
      name:         agentId,
      description:  `Invoke the ${agentId} sub-agent.`,
      parallelSafe: true,
      inputSchema: {
        type: 'object',
        properties: {
          goal:  { type: 'string' },
          input: { type: 'string' },
        },
        required: ['goal', 'input'],
      },
      handler: async (rawInput: unknown) => {
        const { goal, input: subInput } = rawInput as { goal: string; input: string }
        const subConfig = this.subAgentConfigs?.get(agentId)
        if (!subConfig) {
          throw new Error(`Sub-agent config not found: ${agentId}. Pass subAgentConfigs to AgentRuntime.`)
        }

        const childTraceId   = uuidv4()
        const childContextId = uuidv4()
        const taskId         = uuidv4()
        const childRunId     = uuidv4()
        const parent = this.sessionRun
        let run: SessionRun | undefined
        if (parent) {
          const { operation, latest } = await parent.coordinator.acquire(childContextId, {
            kind: 'run', runId: childRunId, parent: parent.operation, traced: !!this.makeChildPort,
          })
          run = new SessionRun(parent.coordinator, operation, latest)
        }
        const identity = {
          taskId, agentId, runId: childRunId, contextId: childContextId,
          ...(run && { operationId: run.operation.operationId, parentOperationId: parent?.operation.operationId }),
        }

        try {
          return await this.spawnChild(subConfig, goal, subInput, childTraceId, identity, run)
        } finally {
          await run?.finish(true)
        }
      },
    }
  }

  private async spawnChild(
    subConfig: AgentConfig, goal: string, subInput: string, childTraceId: string,
    identity: Required<Pick<ChildAgentRecord, 'taskId' | 'agentId' | 'runId' | 'contextId'>> & Pick<ChildAgentRecord, 'operationId' | 'parentOperationId'>,
    run?: SessionRun,
  ): Promise<AgentResult> {
    const { taskId, agentId, runId: childRunId, contextId: childContextId } = identity
    const childRecorder = this.childRecorderFactory?.(subConfig, childContextId, childTraceId) ?? this.recorder
    const parentControl = this.runControl
    const spawnSpan = this.recorder.startSpan('agent.spawn', {
      childAgentId: agentId, taskId, turn: this.turnNumber, childTraceId, childContextId, childRunId,
    })
    await this.recordChild({ ...identity, status: 'running' })
    this.emitAgentSpawned(childRunId, agentId, goal)

    let childPort = this.ioPort
    let finish: ((c: AgentRunCompletedPayload) => Promise<void>) | undefined
    let childCursor: CausalCursor | undefined
    const finishOnce = async (terminal: AgentRunCompletedPayload) => {
      const write = finish
      finish = undefined
      if (write) {
        if (run) await run.confirmTrace(() => write(terminal))
        else await write(terminal)
      }
    }

    try {
      const makePort = this.makeChildPort
      if (makePort) {
        const childEffective = resolveEffectiveBuiltinTools(subConfig, this.effectiveBuiltinTools)
        const attach = () => makePort(childRunId, subConfig, {
          agentId, goal, input: subInput, contextId: childContextId, parentId: this.agentRunId,
          builtinTools: [...childEffective].sort(),
        }, run?.eventIds)
        const built = await (run ? run.confirmTrace(attach) : attach())
        childPort = built.port
        finish = built.finish
        childCursor = built.cursor   // #30: child run gets its own cursor (parent/child isolated)
      }
      const result = await this.factory.spawn({
        config:        subConfig,
        goal,
        input:         subInput,
        contextId:     childContextId,
        agentRunId:    childRunId,
        stateStore:    this.stateStore,
        recorder:      childRecorder,
        ioPort:        childPort,
        causalCursor:  childCursor,
        extraTools:    this.extraTools,
        eventStore:    this.eventStore,
        makeChildPort: this.makeChildPort,
        parentBuiltinTools: this.effectiveBuiltinTools,
        parentRunControl:   parentControl,
        [nativeSession]:    { run },
        control:            this.controlOpts,
      })
      const terminal = completedPayload(result)
      await finishOnce(terminal)
      await this.recordChild({
        ...identity,
        ...terminal,
        status: result.status === 'interrupted' ? 'interrupted' : result.status === 'completed' ? 'success' : 'error',
      })
      this.recorder.recordEvent(spawnSpan, 'agent.spawn.complete', { resultStatus: result.status })
      this.emitAgentReturned(childRunId, terminal)
      spawnSpan.attributes['resultStatus']   = result.status
      spawnSpan.attributes['childTraceId']   = childTraceId
      spawnSpan.attributes['childContextId'] = childContextId
      if (result.checkpointId) spawnSpan.attributes['checkpointId'] = result.checkpointId
      this.recorder.endSpan(spawnSpan, 'ok')
      return result
    } catch (err) {
      const terminal = { status: 'error' as const, error: err instanceof Error ? err.message : String(err) }
      await finishOnce(terminal)
      await this.recordChild({ ...identity, status: 'error' })
      this.emitAgentReturned(childRunId, terminal)
      spawnSpan.attributes['resultStatus'] = 'error'
      this.recorder.endSpan(spawnSpan, 'error')
      throw err
    }
  }

  interrupt(): void {
    if (this.sessionRun) this.sessionRun.interrupted = true
  }

  private async recordChild(record: ChildAgentRecord): Promise<void> {
    this.childRecords.set(record.taskId, record)
    await this.stateStore.set(
      `context:${this.contextId}:children`,
      Array.from(this.childRecords.values()),
    )
  }

  private buildToolContext(
    signal: AbortSignal,
    lineage?: LineageBuffer,
  ): ToolContext {
    const run = this.sessionRun
    const ctx: ToolContext = {
      workingMemory: this.memory,
      agentFactory:  run ? new AgentFactory(opts => run.effect(() => this.factory.spawn(opts))) : this.factory,
      stateStore:    this.stateStore,
      signal,
      requestSkill:  (name: string, scope?: 'turn' | 'session') => this.requestSkill(name, scope),
      currentTurn:   this.currentTurnRaw,
      previousRunId: this.previousRunId,
      // #200 C: the runIds delivered to this turn via projections — the allowlist
      // the selfOnly trace tools gate runId dereference on.
      ...(this.externalProjections?.length
        ? { deliveredRunIds: [...new Set(this.externalProjections.map(p => p.sourceRunId))] }
        : {}),
    }
    // #37/#38: only wire lineage when a sink is present (LLM-state tool calls go
    // through ioPort.invokeTool, which drains the buffer). objectId/relationId are
    // content-addressed so they are identical in record and replay.
    if (lineage) {
      const objectIdFor = (spec: { type: ObjectType; meta?: Record<string, unknown>; hash?: string }) =>
        'obj:' + contentAddressForCanonicalBytes(canonicalize({ type: spec.type, meta: spec.meta ?? null, hash: spec.hash ?? null }))

      // Eager: register + emit object.created now. Used for deliberate artifacts
      // (read_file passage, cite's claim) where the producer event is the anchor.
      ctx.createObject = (spec) => {
        const objectId = objectIdFor(spec)
        lineage.objects.push({ objectId, type: spec.type, ...(spec.hash ? { hash: spec.hash } : {}), ...(spec.meta ? { meta: spec.meta } : {}) })
        this.mintedObjects.set(objectId, { type: spec.type, ...(spec.meta ? { meta: spec.meta } : {}), promoted: true })
        return { objectId }
      }
      // #113 P2 lazy: register a candidate (grep hit) WITHOUT emitting an event.
      // It only becomes an object.created if later promoted by a cite.
      ctx.registerObject = (spec) => {
        const objectId = objectIdFor(spec)
        if (!this.mintedObjects.has(objectId)) {
          this.mintedObjects.set(objectId, { type: spec.type, ...(spec.meta ? { meta: spec.meta } : {}), promoted: false })
        }
        // #160: track ids registered in this call so backfillProducerEventId can anchor them.
        lineage.registeredObjectIds ??= []
        if (!lineage.registeredObjectIds.includes(objectId)) lineage.registeredObjectIds.push(objectId)
        return { objectId }
      }
      // #113 P2: emit object.created for a registered-but-not-yet-emitted object,
      // on first cite. Idempotent — a second cite of the same passage is a no-op.
      ctx.promoteObject = (objectId) => {
        const o = this.mintedObjects.get(objectId)
        if (o && !o.promoted) {
          lineage.objects.push({
            objectId, type: o.type,
            // #160: carry the retrieval turn's respEventId so flushLineage anchors correctly.
            ...(o.producerEventId ? { producerEventId: o.producerEventId } : {}),
            ...(o.meta ? { meta: o.meta } : {}),
          })
          o.promoted = true
        }
      }
      ctx.resolveObject = (objectId) => {
        const o = this.mintedObjects.get(objectId)
        return o ? { type: o.type, ...(o.meta ? { meta: o.meta } : {}) } : undefined
      }
      ctx.createRelation = (spec) => {
        const relationId = 'rel:' + contentAddressForCanonicalBytes(
          canonicalize({ type: spec.type, from: spec.fromObjectId, to: spec.toObjectId }),
        )
        lineage.relations.push({ relationId, type: spec.type, fromObjectId: spec.fromObjectId, toObjectId: spec.toObjectId, ...(spec.meta ? { meta: spec.meta } : {}) })
        return { relationId }
      }
    }
    ctx.recordArtifact = spec => {
      this.producedRecords.push({
        type: spec.type,
        ...(spec.path ? { path: spec.path } : {}),
        ...(spec.objectId ? { objectId: spec.objectId } : {}),
        ...(spec.name ? { name: spec.name } : {}),
        ...(spec.hash ? { hash: spec.hash } : {}),
      })
    }
    return ctx
  }

  private requestSkill(name: string, scope: 'turn' | 'session' = 'turn'): { requested: string; status: string; version?: string; scope?: 'turn' | 'session' } {
    const normalized = name.trim().replace(/\s+skill$/i, '')
    const version = this.config.skills?.[normalized]
    const instructions = this.config.skillInstructions?.[normalized]
    if (!version || !instructions) {
      return { requested: name, status: 'unavailable' }
    }
    this.pendingSkillLoads.push({
      name: normalized,
      instructions,
      scope,
      lifecycle: this.buildSkillLifecyclePayload(normalized, version, instructions),
    })
    return { requested: normalized, status: 'pending_next_epoch', version, scope }
  }

  private applyPendingSkills(): void {
    for (const { name, instructions, scope, lifecycle } of this.pendingSkillLoads) {
      const id = `skill:${name}`
      const existing = this.regions.get(id)
      const previous = this.loadedSkills.get(id) ?? this.lifecycleFromExistingSkill(id, existing)
      // Same version already loaded: preserve createdAt and keep repeated
      // skill_request idempotent.
      if (existing && previous?.version === lifecycle.version) continue
      if (existing && previous) {
        this.emitSkillLifecycle('skill.unloaded', previous)
      }
      this.loadedSkills.set(id, lifecycle)
      this.regions.set(id, makeSkillRegion(name, instructions, scope))
      this.emitSkillLifecycle('skill.loaded', lifecycle)
    }
    this.pendingSkillLoads = []
  }

  private buildSkillLifecyclePayload(name: string, version: string, instructions: string): SkillLifecyclePayload {
    return {
      skillId: `skill:${name}`,
      version,
      source:  'agent-config.skillInstructions',
      sha:     createHash('sha256').update(instructions).digest('hex'),
    }
  }

  private lifecycleFromExistingSkill(id: string, existing: ReturnType<ContextRegions['get']>): SkillLifecyclePayload | undefined {
    if (!existing || !id.startsWith('skill:')) return undefined
    const name = id.slice('skill:'.length)
    const version = this.config.skills?.[name]
    const instructions = (existing.content as { instructions?: unknown }).instructions
    if (!version || typeof instructions !== 'string') return undefined
    return this.buildSkillLifecyclePayload(name, version, instructions)
  }

  // #192: deliver projections merged into the current-turn user message (not a
  // standalone external-context turn). setExternalContext is gone — projections
  // ride along here so they never wedge a role=user turn between history and reply.
  private setCurrentTurn(input: string): void {
    this.regions.set('current-turn', makeCurrentTurnRegion(input, this.externalProjections ?? []))
  }

  // #82: inject per-turn variables into the volatile turn-context region (message
  // section, after history, before current-turn). Skipped when no variables → no
  // empty region, and the system prefix stays byte-stable for prefix cache.
  private setTurnContext(): void {
    if (this.variables && Object.keys(this.variables).length > 0) {
      this.regions.set('turn-context', makeTurnContextRegion(this.variables))
    }
  }

  // #83: inject persistent session vars into the session-stable session-context region
  // (message section, after history, before turn-context). O2: turn `variables` override
  // same-named keys — drop them here so they don't render twice.
  private setSessionContext(): void {
    if (!this.sessionVariables || Object.keys(this.sessionVariables).length === 0) return
    const turnKeys = new Set(this.variables ? Object.keys(this.variables) : [])
    const effective: Record<string, JSONValue> = {}
    for (const [k, v] of Object.entries(this.sessionVariables)) {
      if (!turnKeys.has(k)) effective[k] = v
    }
    if (Object.keys(effective).length > 0) {
      this.regions.set('session-context', makeSessionContextRegion(effective))
    }
  }

  private getCurrentTurn(): string | null {
    const r = this.regions.get('current-turn')
    if (!r) return null
    return currentTurnInput(r.content)
  }

  private appendScratchpadAssistant(content: MessageContent[]): void {
    const id = `scratch:${this.ioPort.uuid()}`
    const hasToolUse = content.some(c => c.type === 'tool_use')
    this.regions.set(id, makeScratchpadAssistantRegion(content, hasToolUse))
  }

  private appendScratchpadToolResults(content: MessageContent[]): void {
    const id = `scratch:${this.ioPort.uuid()}`
    this.regions.set(id, makeScratchpadToolResultRegion(content))
  }

  private toolStrategyFor(toolName: string): ToolResultStrategy | undefined {
    return this.registry.get(toolName)?.resultStrategy
  }

  /**
   * Apply the tool's declared resultStrategy (if any) to a single ToolResult,
   * returning the string content that should go into the tool_result message.
   * Default strategy is 'verbatim' (backwards compatible — pre-PR-E behavior).
   *
   * The raw output is recorded as-is on the tool.responded event (in
   * executeSingleTool / RecordingIOPort); this method only shapes what goes
   * into the LLM's scratchpad message.
   */
  private shapeToolResultForLlm(r: ToolResult, llmSpan: Span): string {
    const strategy = this.toolStrategyFor(r.toolName)
    const defaultShape = { kind: 'truncate', maxChars: 4096, tailHint: true } as const
    const shape = strategy
      ? (r.isError ? (strategy.onError ?? 'verbatim') : (strategy.shape ?? 'verbatim'))
      : defaultShape
    const raw = r.isError ? r.error : r.output
    const rawString = serializeOutput(raw)
    const shaped = applyShape(raw, shape)

    // Only emit tool.shaped when a non-verbatim shape actually changed bytes.
    if (shape !== 'verbatim' && shaped.length !== rawString.length) {
      this.recorder.recordEvent(llmSpan, 'tool.shaped', {
        toolName:    r.toolName,
        toolCallId:  r.toolCallId,
        shapeKind:   typeof shape === 'object' ? shape.kind : shape,
        rawBytes:    rawString.length,
        storedBytes: shaped.length,
        onErrorPath: r.isError,
      })
    }
    return shaped
  }

  private emitRegionDelta(delta: import('../context/ContextRegions.js').RegionChangeDelta, reason: string): void {
    if (!this.rootSpan) return   // pre-run mutations not yet attributable to a root span
    const region = delta.kind === 'added' ? this.regions.get(delta.id) : undefined
    const addedPayload = region ? this.buildRegionAddedPayload(region, reason) : undefined
    const recorderPayload = delta.kind === 'added'
      ? { ...(addedPayload ?? {
        id:        delta.id,
        section:   delta.section,
        target:    delta.target,
        stability: delta.stability,
        reason,
      }) }
      : { id: delta.id, reason }
    this.recorder.recordEvent(this.rootSpan, delta.kind === 'added' ? 'region.added' : 'region.removed', recorderPayload)
    // Also write to the event log so trace HTML / web UI / inspect can see
    // these. Recorder-only (span events) doesn't reach the live event stream.
    if (this.eventStore) {
      // edge 4 (#30): a region.added produced during turn-end crystallization is caused by
      // that turn's boundary. pendingBoundaryId is set only for the crystallization window,
      // so agent-set deltas (header, scratchpad) outside it get no causedBy. Captured here
      // synchronously — emitRegionDelta runs inside the synchronous crystallization call.
      const causedBy = delta.kind === 'added' ? this.pendingBoundaryId : undefined
      // Bypass IOPort for event metadata: these region/boundary events are
      // informational (not consumed by replay's nondet cache), so we mustn't
      // burn an ioPort.uuid()/now() in record mode that replay's skip-write
      // branch wouldn't match. Date.now() / uuid() direct keep record and
      // replay paths symmetric on IOPort consumption.
      this.enqueueTraceWrite(async () => {
        if (addedPayload) await this.persistRegionContent(region!)
        await this.eventStore!.append({
          id:        uuidv4(),
          runId:     this.agentRunId,
          type:      delta.kind === 'added' ? 'region.added' : 'region.removed',
          actor:     this.config.agentId,
          ...(causedBy ? { causedBy } : {}),
          timestamp: Date.now(),
          payload:   delta.kind === 'added'
            ? (addedPayload ?? { id: delta.id, target: delta.target ?? 'system', section: delta.section ?? 'unknown', stability: delta.stability ?? 'volatile', reason })
            : { id: delta.id, reason },
        })
      })
    }

    if (delta.kind === 'removed' && delta.id.startsWith('skill:')) {
      const lifecycle = this.loadedSkills.get(delta.id)
      if (lifecycle) {
        this.emitSkillLifecycle('skill.unloaded', lifecycle)
        this.loadedSkills.delete(delta.id)
      }
    }
  }

  private emitSkillLifecycle(type: 'skill.loaded' | 'skill.unloaded', payload: SkillLifecyclePayload): void {
    if (!this.rootSpan) return
    this.recorder.recordEvent(this.rootSpan, type, { ...payload })
    if (this.eventStore) {
      this.enqueueTraceWrite(async () => {
        await this.eventStore!.append({
          id:        uuidv4(),
          runId:     this.agentRunId,
          type,
          actor:     this.config.agentId,
          timestamp: Date.now(),
          payload,
        })
      })
    }
  }

  private emitAgentSpawned(childRunId: string, agentId: string, goal: string): void {
    if (!this.eventStore) return
    // Bypass IOPort (Date.now/uuidv4 direct): informational event, not consumed
    // by replay's nondet cache. The recorder already carries the agent.spawn
    // span for the trajectory view, so this writes to the event log only.
    this.enqueueTraceWrite(async () => {
      await this.eventStore!.append({
        id:        uuidv4(),
        runId:     this.agentRunId,
        type:      'agent.spawned',
        actor:     this.config.agentId,
        timestamp: Date.now(),
        payload:   { parentRunId: this.agentRunId, childRunId, agentId, goal },
      })
    })
  }

  private emitAgentReturned(childRunId: string, result: AgentRunCompletedPayload): void {
    if (!this.eventStore) return
    // Same IOPort-bypass rationale as emitAgentSpawned: informational event,
    // written to the event log only (recorder already has the spawn span).
    this.enqueueTraceWrite(async () => {
      await this.eventStore!.append({
        id:        uuidv4(),
        runId:     this.agentRunId,
        type:      'agent.returned',
        actor:     this.config.agentId,
        timestamp: Date.now(),
        payload:   { childRunId, ...result },
      })
    })
  }

  private buildRegionAddedPayload(region: Region, reason: string): import('../trace/types.js').RegionAddedPayload {
    let contentHash: string | undefined
    let renderedHash: string | undefined
    try {
      if (this.traceObjectStore) {
        contentHash = this.hashCanonical(region.content)
        const rendered = this.renderRegion(region)
        if (rendered !== undefined) renderedHash = this.hashCanonical(rendered)
      }
    } catch {
      // Region lifecycle events are observability records. Unsupported content
      // shapes should degrade the hash fields, not make ContextRegions.set()
      // fail and change agent behavior.
    }
    return {
      id:        region.id,
      target:    region.target,
      section:   region.section,
      stability: region.stability,
      reason,
      ...(contentHash ? { contentHash } : {}),
      ...(renderedHash ? { renderedHash } : {}),
    }
  }

  private renderRegion(region: Region): unknown {
    return region.format(region.content)
  }

  private hashCanonical(value: unknown): string {
    return contentAddressForCanonicalBytes(canonicalize(value))
  }

  private async persistRegionContent(region: Region): Promise<void> {
    if (!this.traceObjectStore) return
    try {
      await this.traceObjectStore.putCanonical(canonicalize(region.content))
      const rendered = this.renderRegion(region)
      if (rendered !== undefined) {
        await this.traceObjectStore.putCanonical(canonicalize(rendered))
      }
    } catch {
      // Keep trace object storage best-effort. The event remains useful with
      // metadata only if canonicalization/storage rejects a region shape.
    }
  }

  private enqueueTraceWrite(write: () => Promise<void>): void {
    const next = this.traceWriteChain.then(write)
    this.traceWriteChain = next.catch(() => undefined)
    this.pendingTraceWrites.push(next)
  }

  private async flushTraceWrites(): Promise<void> {
    const writes = this.pendingTraceWrites
    this.pendingTraceWrites = []
    const settled = await Promise.allSettled(writes)
    const rejected = settled.find((r): r is PromiseRejectedResult => r.status === 'rejected')
    if (rejected) throw rejected.reason
  }

  private async tryFlushTraceWrites(): Promise<void> {
    try {
      await this.flushTraceWrites()
    } catch {
      // Trace persistence is best-effort and must not change the business
      // outcome of a run. Durable deployments should surface store failures at
      // the store/hosting layer.
    }
  }

  private emitBoundaryApplied(summary: import('../context/lifecycleEngine.js').CrystallizationSummary, boundaryId: string = uuidv4()): void {
    if (!this.rootSpan) return
    this.recorder.recordEvent(this.rootSpan, 'context.boundary.applied', {
      boundary: 'turn-end',
      epoch:    this.regions.getEpoch(),
      crystallization: {
        kept:         summary.kept.length,
        dropped:      summary.dropped.length,
        promoted:     summary.promoted.length,
        archivedPair: summary.archivedPair,
      },
    })
    if (this.eventStore) {
      // Bypass IOPort for event metadata: these region/boundary events are
      // informational (not consumed by replay's nondet cache), so we mustn't
      // burn an ioPort.uuid()/now() in record mode that replay's skip-write
      // branch wouldn't match. Date.now() / uuid() direct keep record and
      // replay paths symmetric on IOPort consumption.
      this.enqueueTraceWrite(async () => {
        await this.eventStore!.append({
          id:        boundaryId,
          runId:     this.agentRunId,
          type:      'context.boundary.applied',
          actor:     this.config.agentId,
          timestamp: Date.now(),
          payload: {
            boundary: 'turn-end',
            epoch:    this.regions.getEpoch(),
            crystallization: {
              kept:         summary.kept.length,
              dropped:      summary.dropped.length,
              promoted:     summary.promoted.length,
              archivedPair: summary.archivedPair,
            },
          },
        })
      })
    }
  }

  private emitContextBudgetApplied(report: ContextBudgetReport): void {
    this.recorder.recordEvent(this.rootSpan, 'context.budget.applied', {
      totalLimit:     report.totalLimit,
      totalEstimated: report.totalEstimated,
      contextEpoch:   report.contextEpoch,
      regions:        JSON.stringify(report.regions),
      notices:        JSON.stringify(report.notices),
    })
    if (!this.eventStore) return
    this.enqueueTraceWrite(async () => {
      await this.eventStore!.append({
        id:        uuidv4(),
        runId:     this.agentRunId,
        type:      'context.budget.applied',
        actor:     this.config.agentId,
        timestamp: Date.now(),
        payload:   report,
      })
    })
  }

  /** Persist a pre-I/O budget terminal so replay can reproduce it without
   * trying to construct an LLM request that never existed. */
  private emitContextBudgetRejected(error: ContextBudgetError): void {
    const payload = contextBudgetErrorEnvelope(error)
    this.recorder.recordEvent(this.rootSpan, 'context.budget.rejected', { ...payload })
    if (!this.eventStore) return
    this.enqueueTraceWrite(async () => {
      await this.eventStore!.append({
        id:        uuidv4(),
        runId:     this.agentRunId,
        type:      'context.budget.rejected',
        actor:     this.config.agentId,
        timestamp: Date.now(),
        payload,
      })
    })
  }

  private emitInitialRegionAdds(): void {
    if (this.initialRegionsEmitted) return
    this.initialRegionsEmitted = true
    for (const region of this.regions._allRegions()) {
      this.emitRegionDelta({
        kind:      'added',
        id:        region.id,
        section:   region.section,
        target:    region.target,
        stability: region.stability,
      }, 'runtime-initialized')
    }
  }

  // Idempotent — safe to call multiple times per turn. Second call is a no-op
  // because runInterTurnEngine deletes the current-turn region (turn-local) on
  // the first run, so the fallback lookup returns undefined and archiving is
  // skipped. Called both from executeFSM before the wait-for-user checkpoint
  // (so the checkpoint sees crystallized state) and from run() after FSM
  // completes (so terminal-state runs also crystallize).
  private crystallizeTurn(userInput?: string): void {
    const cur = this.regions.get('current-turn')
    const input = userInput ?? (cur ? currentTurnInput(cur.content) : undefined)
    if (input === undefined) return
    // #30: mint the boundary event id BEFORE crystallization mutates regions —
    // runInterTurnEngine sets regions (firing region.added) and only calls onBoundary at
    // the end, so the boundary id must already exist for those region.added to point at it.
    const boundaryId = uuidv4()
    this.pendingBoundaryId = boundaryId
    try {
      runInterTurnEngine(this.regions, {
        boundary:   'turn-end',
        userInput:  input,
        now:        this.ioPort.now(),
        onBoundary: (summary) => this.emitBoundaryApplied(summary, boundaryId),
      })
    } finally {
      this.pendingBoundaryId = undefined
    }
  }

  private refreshTransientRegions(state: FSMState, schemas: ToolSchema[]): void {
    // State instructions — re-set every step so changes in state propagate.
    // The state-scoped intraTurn filter (assemble's isActive) means only the
    // current state's region is visible during assembly, but we still need
    // to put it there.
    if (state.instructions) {
      this.regions.set(
        `state-instr:${state.name}`,
        makeStateInstructionsRegion(state.name, state.instructions),
      )
    }

    // Working memory snapshot — written every step (deterministic key order in factory).
    const wmJson = this.memory.toJSON() as { data: Record<string, unknown>; log: unknown[] }
    const wmRegion = makeWmRegion(wmJson.data, wmJson.log)
    if (wmRegion) this.regions.set('wm', wmRegion)
    else this.regions.delete('wm')

    // Tool schemas — re-set per step in case state.tools restricted the set.
    // Clear existing tool regions first (only current schema set is valid).
    for (const r of [...this.regions._allRegions()].filter(r => r.target === 'tool')) {
      this.regions.delete(r.id)
    }
    for (const s of schemas) {
      this.regions.set(`tool:${s.name}`, makeToolSchemaRegion(s))
    }
  }

  private async checkEvents(): Promise<void> {
    if (await this.sessionRun?.checkInterrupted()) {
      const resumeState = this.fsm.currentState.name
      // #175: drive lifecycle at the real interrupt point so the checkpoint
      // captures 'interrupted' (resume restores it). run()'s catch is guarded
      // to not double-signal. The reserved `paused` re-entry is a lifecycle
      // suspend (§5 kept row), not a business transition.
      this.lifecycle.signal('interrupt')
      this.fsm.transitionTo('paused')
      const checkpoint = this.buildCheckpoint(resumeState)
      await this.tryFlushTraceWrites()
      await this.persistCheckpoint(checkpoint)
      const err = new Error('Agent interrupted')
      err.name = 'InterruptSignal'
      throw err
    }
  }

  // #73: build the resume-state checkpoint object. checkpointId is a content-free
  // identifier carrying its run locator and unique snapshot ID. The object is
  // NOT persisted to the stateStore — persistCheckpoint writes it to the event log.
  private buildCheckpoint(_resumeState?: string, currentTurn?: string): AgentCheckpoint {
    // #175 §8/D7: write v2 (explicit schemaVersion + lifecycle). The de-cored
    // single-state runtime resumes by re-entering states[0], so the old `fsm`
    // {currentState,resumeState} is no longer written (`_resumeState` ignored).
    return {
      checkpointId: `checkpoint:v1:${encodeURIComponent(this.agentRunId)}:${uuidv4()}`,
      sequence:    this.turnNumber,
      goal:        this.goal,
      currentTurn: currentTurn ?? this.getCurrentTurn() ?? undefined,
      schemaVersion: CHECKPOINT_SCHEMA_VERSION,
      lifecycle:   { status: this.lifecycle.snapshot().state, resumeKind: 'loop' },
      context: {
        workingMemory: this.memory.toJSON(),
        regions:       this.regions.snapshot(),
      },
      children:      Array.from(this.childRecords.values()),
      meta: {
        agentId:       this.config.agentId,
        agentRunId:    this.agentRunId,
        parentAgentId: this.parentId,
        timestamp:     this.ioPort.now(),
        traceId:       (this.recorder as Partial<InMemoryRecorder>).traceId ?? '',
        contextId:      this.contextId,
      },
    }
  }

  private mergeStopCode(primary: string): string {
    if (this.extraStopCodes.length === 0) return primary
    return [primary, ...this.extraStopCodes].join(',')
  }

  private async ensureTerminalCheckpoint(): Promise<void> {
    if (this.lastCheckpointId || this.fsm.isReservedTerminal()) return
    const checkpoint = this.buildCheckpoint()
    await this.tryFlushTraceWrites()
    await this.persistCheckpoint(checkpoint)
  }

  private async runBudgetFinalize(): Promise<void> {
    const hook = this.config.onBudgetFinalize
    if (!hook) return
    try {
      await hook({
        recordArtifact: artifact => {
          this.producedRecords.push({
            type: artifact.type,
            ...(artifact.path ? { path: artifact.path } : {}),
            ...(artifact.objectId ? { objectId: artifact.objectId } : {}),
            ...(artifact.name ? { name: artifact.name } : {}),
            ...(artifact.hash ? { hash: artifact.hash } : {}),
          })
        },
      })
    } catch {
      this.extraStopCodes.push('FINALIZE_FAILED')
    }
  }

  private buildAgentResult(base: {
    status: AgentResult['status']
    stopReason: StopReason
    stopCode?: string
    output: string
    error?: AgentErrorEnvelope
  }): AgentResult {
    const artifacts: ArtifactRef[] = matchArtifacts(this.effectiveContract, this.producedRecords)
    const partial = computePartial({
      contract: this.effectiveContract,
      artifacts,
      stopReason: base.stopReason,
    })
    return {
      agentRunId: this.agentRunId,
      contextId: this.contextId,
      output: base.output,
      status: base.status,
      stopReason: base.stopReason,
      ...(base.stopCode ? { stopCode: base.stopCode } : {}),
      partial,
      ...(this.lastCheckpointId ? { checkpointId: this.lastCheckpointId } : {}),
      artifacts,
      ...(base.error ? { error: base.error } : {}),
    }
  }

  // #73: persist resume state to the event log (single source of truth) as an
  // agent.checkpoint event, plus a tiny context->runId routing pointer (an index,
  // not state). No stateStore checkpoint blob is written. Requires an eventStore:
  // without one the run cannot be resumed (events are the sole resume substrate).
  private async persistCheckpoint(checkpoint: AgentCheckpoint): Promise<void> {
    const run = this.sessionRun
    if (!this.eventStore || !run) return
    const eventStore = this.eventStore
    const checkpointId = checkpoint.checkpointId!
    await run.confirmTrace(async () => {
      await eventStore.append({
        id:        uuidv4(),
        runId:     this.agentRunId,
        type:      'agent.checkpoint',
        actor:     this.config.agentId,
        timestamp: Date.now(),
        payload:   { checkpoint },
      })
      if (!checkpointFromEvents(await eventStore.readByRunId(this.agentRunId), checkpointId)) {
        throw new Error('Cannot read the prepared checkpoint')
      }
      if (isCrashSafeEventStore(eventStore)) await eventStore.confirmRunDurable(this.agentRunId)
    })
    const latest = { runId: this.agentRunId, checkpointId }
    try {
      if (!await run.coordinator.publish(run.operation, run.latest, latest)) {
        throw sessionError('SESSION_STATE_UNKNOWN', 'Run no longer owns the session checkpoint')
      }
    } catch (cause) {
      run.retain()
      throw cause
    }
    run.latest = latest
    this.lastCheckpointId = checkpointId
  }

  // Load prior state for multi-turn continuation
  async loadCheckpoint(checkpoint: AgentCheckpoint): Promise<void> {
    this.turnNumber = checkpoint.sequence
    // Re-attach format functions dropped by JSON serialization.
    this.regions.restore(rehydrateSnapshot(checkpoint.context.regions))
    this.loadedSkills = new Map()
    for (const r of this.regions._allRegions()) {
      if (r.id.startsWith('skill:')) {
        const lifecycle = this.lifecycleFromExistingSkill(r.id, r)
        if (lifecycle) this.loadedSkills.set(r.id, lifecycle)
      }
    }
    const restoredMemory = WorkingMemory.fromJSON(checkpoint.context.workingMemory)
    Object.assign(this.memory, restoredMemory)
    // #175 §8/D7: the de-cored runtime resumes by re-entering the single user
    // state (states[0]), where the freshly-constructed FSM already sits — so no
    // fsm.restore. readCheckpointLifecycle accepts v1 ({fsm}) and v2 ({lifecycle});
    // a suspended status just means "re-enter the loop" (resumeKind is never a
    // business-state jump). The status is otherwise informational here.
    void readCheckpointLifecycle(checkpoint)
    // Interrupt checkpoints did NOT crystallize (interrupt path saves mid-turn),
    // so scratchpad + current-turn survive in the snapshot. Defer
    // crystallization until run() has a rootSpan, otherwise region.added /
    // region.removed events would be silently dropped and event-sourced context
    // reconstruction would miss the resume boundary.
    this.needsResumeCrystallization = true
  }

  async run(input: string): Promise<AgentResult> {
    return this.withSession(() => this.runTurn(input))
  }

  private async withSession<T>(execute: () => Promise<T>): Promise<T> {
    if (this.replay) return execute()
    const admitted = this.admittedRun
    this.admittedRun = undefined
    let run = admitted
    if (!run) {
      const coordinator = sessionCoordinator(this.stateStore, this.eventStore)
      const { operation, latest } = await coordinator.acquire(this.contextId, {
        kind: 'run', runId: this.agentRunId, reusableRunId: true, parent: this.parentSessionRun?.operation,
      })
      run = new SessionRun(coordinator, operation, latest)
    }
    this.sessionRun = run
    try {
      return await execute()
    } finally {
      run.closeEffects()
      this.sessionRun = undefined
      if (!admitted) await run.finish(!!this.parentSessionRun)
    }
  }

  private async runTurn(input: string): Promise<AgentResult> {
    this.lastCheckpointId = undefined
    this.rootSpan = this.recorder.startSpan('agent.run', {
      agentId:   this.config.agentId,
      goal:      this.goal,
      contextId: this.contextId,
    })
    this.emitInitialRegionAdds()
    if (this.needsResumeCrystallization) {
      this.crystallizeTurn()
      this.needsResumeCrystallization = false
    }

    this.currentTurnRaw = input
    const turnInput = `Goal: ${this.goal}\n\n${input}`
    this.setCurrentTurn(turnInput)
    this.setSessionContext()
    this.setTurnContext()
    this.turnNumber++

    // #175 切片 1.2a：per-run 生命周期，run() 开头重置为 running。
    this.lifecycle = new RunLifecycle()
    this.toolCallsUsed = 0

    // #237: compose deadline + external/parent signal once per run.
    // Start sample uses agent-observable now(); timer re-arms and final gates
    // use nowSample when present so Recording does not log extra clock.read.
    this.runControl?.dispose()
    this.runControl = RunControl.create({
      now: this.ioPort.now(),
      clock: () => this.ioPort.nowSample?.() ?? this.ioPort.now(),
      deadlineAt: this.controlOpts?.deadlineAt,
      signal: this.controlOpts?.signal,
      parent: this.parentRunControl,
    })
    // One resolved IO snapshot per run, bound only to this run's live
    // RunControl signal. Never forward deadlineAt into IOPort effect control:
    // run-level deadline is owned by RunControl (timer + final gates + IOPort
    // clock). Putting deadlineAt on ioControl lets DefaultIOPort pre-expire via
    // wall-clock Date.now() and leak IO_DEADLINE_EXCEEDED into AgentResult.
    // When RunControl trips it aborts this signal; catch maps in-flight
    // IOControlError to the unique RUN_* terminal. Fresh binding each run also
    // keeps child IO on the child RunControl signal (parent-linked), so child
    // deadlines abort in-flight child I/O without sharing a parent snapshot
    // that may omit the child's adjudicated boundary.
    this.ioControl = resolveIOInvocationControl({
      signal: this.runControl.signal,
    })

    try {
      this.runControl.throwIfStopped()
      await this.executeLoop()
      // Turn completed successfully — crystallize.
      this.lifecycle.signal('done')
      this.crystallizeTurn(turnInput)
      // #175/D7: a finished turn leaves a continuation checkpoint in the event
      // log so the next invoke / a fresh instance restores from it (portable
      // session, serve restart recovery). This includes user-defined terminal
      // states (e.g. `completed`, `confirming`) — their final WM must stay
      // recoverable (#172). Only the reserved `paused`/`failed` lifecycle states
      // are excluded: they already persisted their own checkpoint (paused in
      // checkEvents before throwing InterruptSignal), so re-writing here would
      // double-write. Discriminate on reserved-terminal-ness rather than the
      // literal state name, so a non-terminal user state is never excluded.
      if (!this.fsm.isReservedTerminal()) {
        const checkpoint = this.buildCheckpoint()
        await this.tryFlushTraceWrites()
        await this.persistCheckpoint(checkpoint)
      }
      this.recorder.endSpan(this.rootSpan, 'ok')
      return this.buildAgentResult({
        status: 'completed',
        stopReason: 'model_stop',
        output: this.lastTextOutput,
      })
    } catch (err: unknown) {
      if ((err as { code?: string } | null)?.code === 'SESSION_STATE_UNKNOWN') throw err
      if ((err as { code?: string } | null)?.code === 'RUN_INTERRUPTED') {
        try { await this.checkEvents() } catch (interrupted) { err = interrupted }
        if ((err as { code?: string } | null)?.code === 'SESSION_STATE_UNKNOWN') throw err
      }
      const isInterrupt = err instanceof Error && err.name === 'InterruptSignal'
      if (isInterrupt) {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('interrupt')
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'interrupted',
          stopReason: 'interrupted',
          output: this.lastTextOutput,
        })
      }

      const stopEnvelope = runControlErrorEnvelope(err)
        ?? (this.runControl?.stopped
          ? (this.runControl.reason === 'deadline'
            ? { code: 'RUN_DEADLINE_EXCEEDED' as const, message: 'Run deadline exceeded', phase: 'agent_loop' as const, retryable: true as const }
            : { code: 'RUN_CANCELLED' as const, message: 'Run cancelled by caller', phase: 'agent_loop' as const, retryable: true as const })
          : undefined)

      if (err instanceof MaxIterationsError) {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('done')
        await this.ensureTerminalCheckpoint()
        await this.runBudgetFinalize()
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'completed',
          stopReason: 'budget_exhausted',
          stopCode: this.mergeStopCode('MAX_ITERATIONS_EXCEEDED'),
          output: this.lastTextOutput || err.message,
        })
      }

      if (stopEnvelope?.code === 'RUN_DEADLINE_EXCEEDED') {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('done')
        await this.ensureTerminalCheckpoint()
        await this.runBudgetFinalize()
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'completed',
          stopReason: 'deadline',
          stopCode: this.mergeStopCode('RUN_DEADLINE_EXCEEDED'),
          output: this.lastTextOutput || stopEnvelope.message,
        })
      }

      if (stopEnvelope?.code === 'RUN_CANCELLED') {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('interrupt')
        await this.ensureTerminalCheckpoint()
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'interrupted',
          stopReason: 'cancelled',
          stopCode: 'RUN_CANCELLED',
          output: this.lastTextOutput || stopEnvelope.message,
        })
      }

      if (err instanceof IOControlError && err.code === 'IO_DEADLINE_EXCEEDED') {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('done')
        await this.ensureTerminalCheckpoint()
        await this.runBudgetFinalize()
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'completed',
          stopReason: 'deadline',
          stopCode: this.mergeStopCode('IO_DEADLINE_EXCEEDED'),
          output: this.lastTextOutput || err.message,
        })
      }

      if (err instanceof IOControlError && err.code === 'IO_CANCELLED') {
        if (this.lifecycle.state === 'running') this.lifecycle.signal('interrupt')
        await this.ensureTerminalCheckpoint()
        this.recorder.endSpan(this.rootSpan, 'ok')
        return this.buildAgentResult({
          status: 'interrupted',
          stopReason: 'cancelled',
          stopCode: 'IO_CANCELLED',
          output: this.lastTextOutput || err.message,
        })
      }

      this.lifecycle.signal('error')
      this.recorder.endSpan(this.rootSpan, 'error')
      await this.ensureTerminalCheckpoint()
      const structuredError: AgentErrorEnvelope | undefined = stopEnvelope
        ?? (err instanceof IOControlError
          ? err.envelope
          : err instanceof LlmInvocationError
            ? err.envelope
            : err instanceof ContextBudgetError
              ? contextBudgetErrorEnvelope(err)
              : modelErrorEnvelope(err))
      const output = structuredError?.message
        ?? (err instanceof Error ? err.message : String(err))
      return this.buildAgentResult({
        status: 'error',
        stopReason: 'runtime_error',
        stopCode: structuredError?.code,
        output,
        error: structuredError,
      })
    } finally {
      this.sessionRun?.closeEffects()
      this.runControl?.dispose()
      this.runControl = undefined
      this.ioControl = undefined
      await this.tryFlushTraceWrites()
      await this.recorder.flush()
    }
  }

  /** #175: the run's lifecycle state (running/paused/interrupted/completed/failed). */
  get lifecycleState(): RunLifecycleState {
    return this.lifecycle.state
  }

  // Continue an existing session with new user input
  async continueTurn(input: string): Promise<AgentResult> {
    return this.withSession(async () => {
      this.setCurrentTurn(input)
      this.turnNumber++
      return this.runTurn(input)
    })
  }

  // Public so Milkie can drive multi-turn execution directly.
  //
  // #175 de-core: the multi-state state-stepping outer loop is gone. A run now
  // executes its SINGLE authored user state (the loop body), driven to its
  // outcome. There is no user-state→user-state business transition; what remains
  // is the single state's own loop (LLM tool-loop or one action) plus the
  // lifecycle re-entry handled in checkEvents (interrupt→paused) and
  // executeSingleTool (retry via error_handling).
  async executeFSM(): Promise<void> {
    return this.withSession(() => this.executeLoop())
  }

  private async executeLoop(): Promise<void> {
    this.runControl?.throwIfStopped()
    const state = this.fsm.currentState
    // A run can be resumed straight into a reserved terminal state (paused/failed)
    // — nothing to execute.
    if (state.name === 'paused' || state.name === 'failed') return

    if (state.type === 'llm') {
      await this.runLLMState(state)
    } else if (state.type === 'action') {
      await this.runActionState(state)
    } else {
      throw new Error(`Unknown state type: ${(state as FSMState).type}`)
    }
  }

  private async runLLMState(state: FSMState): Promise<void> {
    const maxIter = state.max_iterations ?? 20
    let iterations = 0

    while (true) {
      await this.checkEvents()
      this.runControl?.throwIfStopped()

      if (iterations >= maxIter) {
        throw new MaxIterationsError(state.name, maxIter)
      }
      iterations++

      const tools   = this.registry.getForState(state.tools)
      const schemas = this.registry.toSchemas(tools)

      this.refreshTransientRegions(state, schemas)

      const scope: AssembleScope = {
        currentState:  state.name,
        currentTurnId: `turn-${this.turnNumber}`,
        currentEpoch:  this.regions.getEpoch(),
      }
      const assembled = assemble(this.regions, scope)
      const requestFields = {
        model: this.config.model?.model ?? '',
        ...(assembled.cacheBreakpoint ? { cacheBreakpoint: assembled.cacheBreakpoint } : {}),
      }
      const recordedDecision = this.replayContextBudgetDecisions?.shift()
      if (recordedDecision?.kind === 'rejected') {
        throw new ContextBudgetError(
          recordedDecision.error.code,
          recordedDecision.error.region as import('../context/budget.js').ContextBudgetRegion | undefined,
          recordedDecision.error.limit,
          recordedDecision.error.estimated,
        )
      }
      const recordedBudget = recordedDecision?.kind === 'applied' ? recordedDecision.report : undefined
      let budgeted
      try {
        budgeted = recordedBudget || this.replayContextBudgetDecisions === undefined
          ? applyContextBudget(
            assembled.budgetItems,
            recordedBudget
              ? { maxInputTokens: recordedBudget.totalLimit, regionCaps: recordedBudget.regionCaps }
              : this.config.contextBudget,
            this.regions.getEpoch(),
            requestFields,
          )
          : {
            system:   assembled.system,
            messages: assembled.messages,
            ...(assembled.tools ? { tools: assembled.tools } : {}),
            report: undefined,
          }
      } catch (error) {
        if (error instanceof ContextBudgetError) this.emitContextBudgetRejected(error)
        throw error
      }
      if (budgeted.report) this.emitContextBudgetApplied(budgeted.report)
      const request: ModelRequest = {
        model:    requestFields.model,
        system:   budgeted.system,
        messages: budgeted.messages,
        ...(budgeted.tools ? { tools: budgeted.tools } : {}),
        ...(assembled.cacheBreakpoint ? { cacheBreakpoint: assembled.cacheBreakpoint } : {}),
      }
      await this.tryFlushTraceWrites()

      const llmSpan = this.recorder.startSpan('llm.call', {
        provider:     this.config.model?.provider ?? '',
        model:        this.config.model?.model ?? '',
        turn:         this.turnNumber,
        state:        state.name,
        loadedSkills: [...this.regions._allRegions()]
          .filter(r => r.section === 'persistent-skills' || r.section === 'session-skills')
          .map(r => (r.content as { name: string }).name),
        contextEpoch: this.regions.getEpoch(),
      })

      let response
      try {
        await this.checkEvents()
        this.runControl?.throwIfStopped()
        response = await this.ioPort.invokeLLM(request, {
          onEvent: this.onModelEvent,
          control: this.ioControl,
        })
        // #237: gateway may ignore AbortSignal and still resolve after stop.
        // Gate before any success-path state transfer / completion.
        this.runControl?.throwIfStopped()
      } catch (err) {
        // Only merge when RunControl already adjudicated a stop reason.
        if (this.runControl?.stopped) {
          this.runControl.mergeAbort(err)
        }
        throw err
      }

      this.recorder.recordEvent(llmSpan, 'usage', {
        inputTokens:         response.usage?.inputTokens,
        outputTokens:        response.usage?.outputTokens,
        cacheReadTokens:     response.usage?.cacheReadTokens,
        cacheCreationTokens: response.usage?.cacheCreationTokens,
        cacheHitRate:        response.usage?.cacheReadTokens !== undefined && (response.usage?.inputTokens ?? 0) > 0
                               ? response.usage.cacheReadTokens / response.usage.inputTokens
                               : undefined,
      })
      this.recorder.endSpan(llmSpan, 'ok')

      // Append assistant turn to context
      this.appendScratchpadAssistant(response.content)

      // Capture text output
      for (const c of response.content) {
        if (c.type === 'text' && c.text) {
          this.lastTextOutput = c.text
        }
      }

      await this.checkEvents()
      this.runControl?.throwIfStopped()

      // --- Decide next step ---

      if (response.toolCalls.length > 0) {
        const results = await this.executeTools(response.toolCalls, state.tools)
        await this.checkEvents()
        this.runControl?.throwIfStopped()

        // Append tool results to context. shapeToolResultForLlm may emit
        // tool.shaped events on llmSpan; InMemoryRecorder.recordEvent only
        // pushes to span.events (doesn't check endTime), so emitting after
        // endSpan is fine — keeps llmSpan close to LLM-call boundary so
        // sub-agent spawning (inside executeTools) sees a closed parent span.
        const toolResultContent: MessageContent[] = results.map(r => ({
          type:        'tool_result' as const,
          tool_use_id: r.toolCallId,
          content:     this.shapeToolResultForLlm(r, llmSpan),
          is_error:    r.isError,
        }))
        this.appendScratchpadToolResults(toolResultContent)
        this.applyPendingSkills()

        // Tool calls → the autonomous loop keeps running (the `continue` signal).
        continue
      }

      // Pure text output → the run is done (the `done` signal). run() crystallizes
      // and signals the lifecycle.
      return
    }
  }

  private async runActionState(state: FSMState): Promise<void> {
    await this.checkEvents()
    this.runControl?.throwIfStopped()

    if (!state.handler) {
      // No handler — nothing to do; the run is done.
      return
    }

    const tool = this.registry.get(state.handler)
    if (!tool) {
      throw new Error(`Action handler "${state.handler}" not found in tool registry`)
    }

    const actionInput = {
      goal:  this.goal,
      input: `Context: ${JSON.stringify(this.memory.toJSON())}\nCurrent turn: ${this.getCurrentTurn() ?? ''}`,
    }

    if (!this.tryConsumeToolCall()) {
      const error = this.toolCallBudgetExceededError()
      const span = this.recorder.startSpan('tool.call', {
        toolName: state.handler,
        turn:     this.turnNumber,
        state:    state.name,
      })
      try {
        await this.ioPort.invokeTool(
          state.handler,
          actionInput,
          async () => { throw error },
          { control: this.ioControl },
        )
      } catch (caught) {
        if (caught instanceof IOControlError) {
          this.recorder.endSpan(span, 'error')
          throw caught
        }
        // The synthetic rejection is recorded by RecordingIOPort before this action fails.
      }
      this.recorder.recordEvent(span, 'tool.result', { error: error.message, code: error.code })
      this.recorder.endSpan(span, 'error')
      throw error
    }
    // #237: action-state must cross IIOPort.invokeTool so recording/replay and
    // run-control share the same boundary as LLM-loop tools. Replay serves the
    // cached tool.responded and never re-enters the live handler.
    const span = this.recorder.startSpan('tool.call', {
      toolName: state.handler,
      turn:     this.turnNumber,
      state:    state.name,
    })

    try {
      this.runControl?.throwIfStopped()
      const run = this.sessionRun
      const control = this.runControl
      const output = await this.ioPort.invokeTool(
        state.handler,
        actionInput,
        signal => {
          const execute = () => {
            // The delayed I/O callback must still belong to this run, and its
            // clock must pass the original run's cancellation/deadline gate.
            control?.assertInvocationAllowed(this.ioPort.nowSample?.() ?? this.ioPort.now())
            return tool.handler(actionInput, this.buildToolContext(signal))
          }
          return run ? run.effect(execute) : execute()
        },
        // Action states have no model tool_use id; keep metadata minimal and
        // stable so record/replay hashes match across paths.
        {
          toolCallId: `action:${state.name}:${state.handler}`,
          control: this.ioControl,
        },
      )

      this.runControl?.throwIfStopped()
      // Match LLM-tool path: capture WM mutations for replay (handler not re-run).
      if (this.replayWmSnapshots) {
        const snap = this.replayWmSnapshots.shift()
        if (snap !== undefined) Object.assign(this.memory, WorkingMemory.fromJSON(snap))
      } else if (this.eventStore) {
        await this.eventStore.append({
          id:        uuidv4(),
          runId:     this.agentRunId,
          type:      'wm.mutated',
          actor:     this.config.agentId,
          timestamp: Date.now(),
          payload:   { snapshot: this.memory.toJSON() },
        })
      }
      span.attributes['output'] = output
      this.recorder.endSpan(span, 'ok')
      if (output && typeof output === 'string') this.lastTextOutput = output
    } catch (err) {
      this.recorder.endSpan(span, 'error')
      // #237: preserve adjudicated RUN_* from the execute-boundary gate.
      if (runControlErrorEnvelope(err) || this.runControl?.stopped) {
        if (this.runControl) this.runControl.mergeAbort(err)
      }
      // An action handler failing surfaces as a run error (the `error` signal),
      // not a business transition. Re-throw so run() catches it and signals failed.
      throw err instanceof Error ? err : new Error(String(err))
    }

    await this.checkEvents()
  }

  private async executeTools(
    calls: ToolCall[],
    allowedTools?: string[],
  ): Promise<ToolResult[]> {
    this.runControl?.throwIfStopped()
    const tools    = this.registry.getForState(allowedTools)
    const toolMap  = new Map(tools.map(t => [t.name, t]))
    const batchId  = this.ioPort.uuid()

    const parallel: typeof calls = []
    const serial:   typeof calls = []

    for (const call of calls) {
      if (toolMap.get(call.name)?.parallelSafe) {
        parallel.push(call)
      } else {
        serial.push(call)
      }
    }

    const results: ToolResult[] = []

    if (parallel.length > 0) {
      const settled = await Promise.allSettled(
        parallel.map(c => this.executeSingleTool(c, batchId))
      )
      // Parallel siblings already in-flight may finish; once control has stopped,
      // do not accept their success as a path into further scheduling.
      this.runControl?.throwIfStopped()
      const controlFailure = settled.find(
        (result): result is PromiseRejectedResult =>
          result.status === 'rejected' && result.reason instanceof IOControlError,
      )
      if (controlFailure) throw controlFailure.reason
      for (const r of settled) {
        if (r.status === 'fulfilled') {
          results.push(r.value)
          continue
        }
        // #237: run-stop must not be demoted into a per-tool error row.
        if (runControlErrorEnvelope(r.reason) || this.runControl?.stopped) {
          if (this.runControl) this.runControl.mergeAbort(r.reason)
          throw r.reason
        }
        results.push({
          toolCallId: '', toolName: '', output: null, error: String(r.reason), isError: true, duration: 0,
        })
      }
    }

    for (const call of serial) {
      // Gate every serial start: a prior long tool may have crossed the deadline.
      this.runControl?.throwIfStopped()
      results.push(await this.executeSingleTool(call, null))
    }

    this.runControl?.throwIfStopped()
    return results
  }

  private tryConsumeToolCall(): boolean {
    if (this.maxToolCalls === undefined) return true
    if (this.toolCallsUsed >= this.maxToolCalls) return false
    this.toolCallsUsed += 1
    return true
  }

  private toolCallBudgetExceededError(): Error & { code: string; retryable: boolean } {
    return Object.assign(new Error(`Tool call budget exceeded (max_tool_calls=${this.maxToolCalls})`), {
      code: 'TOOL_CALL_BUDGET_EXCEEDED',
      retryable: false,
    })
  }

  private async executeSingleTool(
    call: ToolCall,
    batchId: string | null,
  ): Promise<ToolResult> {

    // drains it into object.created/relation.created right after tool.responded.
    const lineage: LineageBuffer = { objects: [], relations: [] }
    // #160: backfill producerEventId on lazily-registered objects once RecordingIOPort
    // generates the respEventId for this call (the actual retrieval anchor).
    lineage.backfillProducerEventId = (respEventId) => {
      for (const id of lineage.registeredObjectIds ?? []) {
        const o = this.mintedObjects.get(id)
        if (o && !o.producerEventId) o.producerEventId = respEventId
      }
    }

    const maxRetries = 3

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      // Gate before every attempt, including post-backoff retries.
      this.runControl?.throwIfStopped()
      const start = this.ioPort.now()
      const span  = this.recorder.startSpan('tool.call', {
        toolName:        call.name,
        toolCallId:      call.id,
        input:           call.input,
        turn:            this.turnNumber,
        attempt,
        parallelBatchId: batchId ?? undefined,
      })
      if (!this.tryConsumeToolCall()) {
        const error = this.toolCallBudgetExceededError()
        try {
          await this.ioPort.invokeTool(
            call.name,
            call.input,
            async () => { throw error },
            { toolCallId: call.id, control: this.ioControl },
          )
        } catch (caught) {
          if (caught instanceof IOControlError) {
            this.recorder.endSpan(span, 'error')
            throw caught
          }
          // The synthetic rejection is recorded by RecordingIOPort and becomes the ToolResult below.
        }
        const duration = this.ioPort.now() - start
        this.recorder.recordEvent(span, 'tool.result', { error: error.message, code: error.code })
        this.recorder.endSpan(span, 'error')
        return {
          toolCallId: call.id,
          toolName: call.name,
          output: null,
          error: JSON.stringify({ code: error.code, message: error.message }),
          isError: true,
          duration,
        }
      }


      // #245: resolve control-tool protocol before try block so controlResolved
      // / protocolReject are available in catch for error reporting.
      const controlResolved = CONTROL_TOOL_NAMES.has(call.name)
        ? resolveControlToolCall(call)
        : undefined
      const protocolReject = controlResolved && !controlResolved.ok ? controlResolved : undefined
      const effectiveInput = controlResolved?.ok ? controlResolved.input : call.input

      try {

        const run = this.sessionRun
        const control = this.runControl
        const output   = await this.ioPort.invokeTool(
          call.name,
          effectiveInput,
          signal => {
            const execute = () => {
              // #237: sample the admitted run's clock at the actual handler,
              // not only when dispatching through a possibly delayed IOPort.
              control?.assertInvocationAllowed(this.ioPort.nowSample?.() ?? this.ioPort.now())
              // #245: only reject when repair fails or schema is invalid.
              if (protocolReject) {
                throw Object.assign(new Error(protocolReject.message), { code: protocolReject.code })
              }
              if (!CONTROL_TOOL_NAMES.has(call.name) && call.invalidArguments) {
                throw Object.assign(new Error(call.invalidArguments.message), { code: call.invalidArguments.code })
              }
              return this.registry.execute(call.name, effectiveInput, this.buildToolContext(signal, lineage))
                .catch(handlerErr => {
                  if (CONTROL_TOOL_NAMES.has(call.name)) {
                    const message = handlerErr instanceof Error ? handlerErr.message : String(handlerErr)
                    throw Object.assign(new Error(message), { code: TOOL_EXECUTION_ERROR })
                  }
                  throw handlerErr
                })
            }
            return run ? run.effect(execute) : execute()
          },
          {
            toolCallId: call.id,
            lineage,
            invalidArguments: protocolReject
              ? undefined
              : call.invalidArguments,
            control: this.ioControl,
          },
        )


        // Tool may ignore AbortSignal and resolve after stop — do not transfer success.
        this.runControl?.throwIfStopped()
        span.attributes['output'] = output
        // SPIKE(#73): event-source tool WM side-effects so replay reconstructs them.
        // Replay does NOT re-run the handler (ReplayingIOPort serves cached output),
        // so WM writes are lost unless captured here. Record a wm.mutated snapshot;
        // on replay, restore WM from the recorded snapshot (value frozen → no L1/L2).
        if (this.replayWmSnapshots) {
          const snap = this.replayWmSnapshots.shift()
          if (snap !== undefined) Object.assign(this.memory, WorkingMemory.fromJSON(snap))
        } else if (this.eventStore) {
          await this.eventStore.append({
            id:        uuidv4(),
            runId:     this.agentRunId,
            type:      'wm.mutated',
            actor:     this.config.agentId,
            timestamp: Date.now(),
            payload:   { snapshot: this.memory.toJSON() },  // toJSON() deep-clones (frozen)
          })
        }
        const duration = this.ioPort.now() - start
        this.recorder.recordEvent(span, 'tool.result', { output })
        this.recorder.endSpan(span, 'ok')
        return { toolCallId: call.id, toolName: call.name, output, isError: false, duration }
      } catch (err) {
        // #237: run-stop from the actual execute boundary (or in-flight abort after
        // RunControl tripped) must not be demoted into a per-tool error row.
        if (runControlErrorEnvelope(err) || this.runControl?.stopped) {
          this.recorder.endSpan(span, 'error')
          if (this.runControl) this.runControl.mergeAbort(err)
          throw err instanceof Error ? err : new Error(String(err))
        }
        if (err instanceof IOControlError) {
          this.recorder.endSpan(span, 'error')
          throw err
        }
        const retryable = (err as { retryable?: boolean }).retryable === true
        const isLastAttempt = attempt === maxRetries - 1
        const duration      = this.ioPort.now() - start

        if (!retryable || isLastAttempt) {
          const error = err instanceof Error ? err.message : String(err)
          const errCode = typeof (err as { code?: unknown }).code === 'string'
            ? (err as { code: string }).code
            : undefined
          // #245: prefer protocol error codes (from repair/schema validation) over
          // the original #219 invalidArguments, so schema failures after successful
          // repair report the correct code.
          const structured =
            errCode === 'TOOL_ARGUMENTS_SCHEMA_INVALID'
              || errCode === 'TOOL_ARGUMENTS_INVALID_JSON'
              || errCode === TOOL_EXECUTION_ERROR
              ? { code: errCode, message: error }
              : protocolReject
                ? { code: protocolReject.code, message: protocolReject.message }
                : call.invalidArguments
                  ? { code: call.invalidArguments.code, message: call.invalidArguments.message }
                  : CONTROL_TOOL_NAMES.has(call.name)
                    ? { code: TOOL_EXECUTION_ERROR, message: error }
                    : error
          this.recorder.endSpan(span, 'error')
          return {
            toolCallId: call.id,
            toolName:   call.name,
            output:     null,
            error:      structured,
            isError:    true,
            duration,
          }
        }

        this.recorder.endSpan(span, 'error')

        // §5 kept rows: error escalation (`X → error_handling`) and retry-back
        // (`error_handling → X`) are lifecycle re-entries on the single user
        // state, not business transitions.
        const retryFromState = this.fsm.currentState.name
        this.fsm.transitionTo('error_handling', { name: 'error' })
        await waitWithIOInvocationControl(500, this.ioControl, 'tool')
        // Deadline may elapse during backoff — do not start another attempt.
        this.runControl?.throwIfStopped()
        this.fsm.transitionTo(retryFromState, { name: 'RETRY' })
      }
    }

    // Should never reach here — TypeScript requires explicit return
    return { toolCallId: call.id, toolName: call.name, output: null, error: 'Unexpected retry exhaustion', isError: true, duration: 0 }
  }
}

// Keep the original class declaration for constructor identity, name, and stack frames.
export { AgentRuntime as AgentRunExecutor }

function contextBudgetErrorEnvelope(error: ContextBudgetError): ContextBudgetErrorEnvelope {
  return {
    code:      error.code,
    message:   error.message as ContextBudgetErrorEnvelope['message'],
    phase:     'context_budget',
    retryable: false,
    ...(error.region ? { region: error.region } : {}),
    limit:     error.limit,
    estimated: error.estimated,
  }
}
