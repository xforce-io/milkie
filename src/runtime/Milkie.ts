import { completedPayload } from './resultEnvelope.js'
import { v4 as uuid } from 'uuid'
import { checkpointFromEvents } from '../trace/diagnostics/checkpointFromEvents.js'
import { runEventsToMessages } from '../trace/diagnostics/sessionHistory.js'
import matter from 'gray-matter'
import fs from 'fs'
import path from 'path'
import type { AgentConfig, FSMDefinition, ModelConfig } from '../types/agent.js'
import type {
  AgentInvokeRequest,
  AgentResult,
  AttachProjectionRequest,
  ContextProjection,
  JSONValue,
  Message,
} from '../types/common.js'
import type { IStateStore, AgentCheckpoint } from '../types/store.js'
import type { ToolDefinition } from '../types/tool.js'
import type {
  IModelGateway,
  IOInvocationControl,
  ModelEvent,
  ModelRequest,
  ModelResponse,
} from '../types/model.js'
import { aggregateStream } from '../gateway/StreamAggregator.js'
import type { ResolvedManifest } from '../types/trajectory.js'
import { MemoryStore } from '../store/MemoryStore.js'
import { InMemoryRecorder } from '../trajectory/InMemoryRecorder.js'
import { TrajectoryStore } from '../trajectory/TrajectoryStore.js'
import { createGateway } from '../gateway/GatewayFactory.js'
import { AgentRunExecutor, type ContextBudgetReplayDecision, type MakeChildPort } from './AgentRuntime.js'
import type { ContextBudgetReport } from '../context/budget.js'
import type { ContextBudgetErrorEnvelope } from '../types/model.js'
import { readCheckpointLifecycle } from './checkpointSchema.js'
import {
  DefaultIOPort,
  resolveIOInvocationControl,
  type IIOPort,
} from './IOPort.js'
import type { IEventStore } from '../trace/EventStore.js'
import { isCrashSafeEventStore, isIdempotentEventStore, isManagedRunEventStore } from '../trace/EventStore.js'
import { isNewEvent } from '../trace/eventIdentity.js'
import { RecordingIOPort } from '../trace/RecordingIOPort.js'
import { CausalCursor } from '../trace/CausalCursor.js'
import type { ITraceObjectStore } from '../trace/TraceObjectStore.js'
import { CacheIndex } from '../trace/CacheIndex.js'
import { ReplayingIOPort } from '../trace/ReplayingIOPort.js'
import { ReplayError } from '../trace/ReplayError.js'
import { ReplayDivergenceError } from '../trace/ReplayDivergenceError.js'
import { extractRunSnapshot } from '../trace/RunSnapshot.js'
import { summarizeRun, TraceInspectError, type RunSummary } from '../trace/summarizeRun.js'
import type { Event, AgentRunStartedPayload, TaskOutcomeRecordedPayload, TrustedProviderFamily } from '../trace/types.js'
import { makeTraceTools } from '../tools/trace.js'
import type {
  FinalizationAttemptResult,
  FinalizeTaskOutcomeInput,
  RecordTaskOutcomeInput,
  TaskOutcome,
  TaskOutcomeFinalization,
} from '../types/outcome.js'
import {
  TaskOutcomeError,
  TaskOutcomeFinalizationConfigurationError,
  TaskOutcomeFinalizationValidationError,
  TaskOutcomeRunNotFoundError,
} from '../types/outcome.js'
import type { ITaskOutcomeFinalizationStore } from '../outcome/TaskOutcomeFinalizationStore.js'
import {
  assertFinalizationId,
  assembleFinalization,
  buildRecordWithoutHash,
  normalizeFinalizationIntent,
  snapshotFinalization,
} from '../outcome/finalizationHash.js'
import {
  assertDurabilityCompatibility,
  buildEvidenceContext,
  confirmEvidenceDurable,
  resolveAgainstExisting,
  validateEvidenceRefs,
} from '../outcome/validateEvidence.js'
import {
  type PortableSession,
  PORTABLE_SESSION_SCHEMA_VERSION,
  collectRunTree,
  preparePortableSession,
  projectPortableRunTree,
} from './PortableSession.js'
import { sessionError, type CheckpointReference, type RecoveryAudit, type SessionOperation, type SessionCoordinator, type SessionOperationTarget } from './SessionCoordinator.js'
import { nativeSession, SessionRun, sessionCoordinator } from './SessionRun.js'
import { getLogger, type ServiceLogger } from '../logging/logger.js'

export { SessionImportConflictError } from './SessionCoordinator.js'

/**
 * #137: read-only run-state of a context, projected from its latest checkpoint.
 * `paused` ⇔ the FSM stopped in the reserved `paused` state (entered only via
 * interrupt); `resumable` ⇔ a paused checkpoint exists to /resume from.
 * `interruptSignaled` belongs to the active operation, not the checkpoint.
 */
export interface ContextRunState {
  contextId:         string
  exists:            boolean
  paused:            boolean
  resumable:         boolean
  currentState:      string | null
  interruptSignaled: boolean
  activeOperation?: SessionOperation
  latestCheckpoint?: CheckpointReference
}

interface RunObserver {
  onRunAdmitted?: (runId: string) => void
}

function abandonedEvent(runId: string, id: string, timestamp: number): Event {
  return {
    id, runId, timestamp, type: 'agent.run.completed', actor: 'runtime',
    payload: {
      status: 'interrupted',
      error: { code: 'RUN_ABANDONED', message: 'Run was abandoned before recovery.', phase: 'recovery', retryable: true },
    },
  }
}

export interface MilkieOptions {
  /**
   * #99: required — no silent in-memory fallback. Choose the backend explicitly:
   * MemoryStore (tests / single-process), SQLiteStore (same-host persistence),
   * RedisStore (cross-process production). MemoryStore does NOT satisfy #83's
   * cross-process context vars.
   */
  stateStore:       IStateStore
  gateway?:         IModelGateway   // override all agents; if omitted, each agent uses its own adapter
  defaultModel?:    ModelConfig     // fallback model for agents that declare no model block
  tools?:           ToolDefinition[]
  trajectoryStore?: TrajectoryStore
  /**
   * Optional Agent Trace event store. When provided, every agent run is
   * recorded as an append-only event stream (LLM and tool I/O paired
   * requested/responded events). The stored events are the run's source
   * of truth for replay/fork/diff/lineage operations.
   *
   * When omitted, runs execute with no event log; Trajectory remains the
   * only observability surface (Phase 2 behavior).
   */
  eventStore?:      IEventStore
  traceObjectStore?: ITraceObjectStore
  /**
   * #227 / s-017: immutable task outcome finalization store.
   * Must be configured explicitly — no silent Memory fallback.
   */
  outcomeFinalizationStore?: ITaskOutcomeFinalizationStore
  /** #79：服务日志 logger；缺省用进程级 getLogger()。测试注入内存 sink。 */
  logger?:          ServiceLogger
}

export class Milkie {
  private readonly stateStore:      IStateStore
  private readonly sessions:        SessionCoordinator
  private readonly gatewayOverride: IModelGateway | null
  private readonly defaultModel:    ModelConfig | null
  private readonly extraTools:      ToolDefinition[]
  private readonly trajectoryStore: TrajectoryStore | null
  private readonly eventStore:      IEventStore | null
  private readonly traceObjectStore: ITraceObjectStore | null
  private readonly outcomeFinalizationStore: ITaskOutcomeFinalizationStore | null
  private readonly log:             ServiceLogger

  private readonly agents:   Map<string, AgentConfig> = new Map()

  constructor(opts: MilkieOptions) {
    if (!opts?.stateStore) {
      throw new Error(
        'Milkie requires an explicit stateStore. Pass MemoryStore for tests/single-process, ' +
        'SQLiteStore for same-host persistence, or RedisStore for cross-process production.',
      )
    }
    this.stateStore      = opts.stateStore
    this.gatewayOverride = opts.gateway          ?? null
    this.defaultModel    = opts.defaultModel     ?? null
    this.extraTools      = [...(opts.tools ?? [])]   // copy: never mutate the caller's array
    this.trajectoryStore = opts.trajectoryStore  ?? null
    this.eventStore      = opts.eventStore       ?? null
    this.sessions        = sessionCoordinator(this.stateStore, this.eventStore)
    this.traceObjectStore = opts.traceObjectStore ?? null
    this.outcomeFinalizationStore = opts.outcomeFinalizationStore ?? null
    this.log             = opts.logger           ?? getLogger()

    // #196: self-explain read-trace tools (get_execution/get_lineage) are generic
    // capabilities — register them wherever an eventStore exists, symmetric with the
    // write-side lineageTools that AgentRuntime registers unconditionally. Previously
    // these were only wired via loadStandardAgents(), which the serve --agent path
    // never calls, leaving serve agents unable to self-explain.
    //
    // selfOnly: this generic registration withholds the diagnoser privilege of reading
    // an ARBITRARY runId — without it a shared serve instance would let one session read
    // another's recorded I/O (#196 P1). It is NOT a blanket ban on the runId axis: a
    // selfOnly agent may dereference a runId DELIVERED to it via a projection
    // (ctx.deliveredRunIds, #200 C), so a consumer can reach the execution/lineage/I/O of
    // "the report delivered to me". The full version, registered later by name via
    // loadStandardAgents(), upgrades these to honour any runId.
    if (this.eventStore) {
      this.extraTools.push(...makeTraceTools(this.eventStore, this.traceObjectStore ?? undefined, { selfOnly: true }))
    }
  }

  private resolveModel(config: AgentConfig, tier?: string): ModelConfig | undefined {
    // #126: a given+matched tier wins; otherwise fall back to the default model
    // (no throw — serve configured with only a default stays usable for any tier).
    if (tier && config.models?.[tier]) return config.models[tier]
    if (tier) this.log.warn({ mod: 'runtime', agentId: config.agentId, tier }, 'tier not found; falling back to default model')
    return config.model ?? this.defaultModel ?? undefined
  }

  private resolveGateway(config: AgentConfig, tier?: string): IModelGateway {
    if (this.gatewayOverride) return this.gatewayOverride
    const model = this.resolveModel(config, tier)
    if (!model) {
      throw new Error(
        `Agent "${config.agentId}" has no model and Milkie has no gateway or defaultModel; ` +
        `built-in agents need a gateway or defaultModel at construction.`)
    }
    return createGateway(model, this.log.child({ mod: 'gateway' }))
  }

  /**
   * Closed provider family for LLM failure sanitizer. Only GatewayFactory paths
   * produce a trusted family; injected/custom gateways are `unknown`.
   */
  private trustedProviderFamily(config: AgentConfig, tier?: string): TrustedProviderFamily | 'unknown' {
    if (this.gatewayOverride) return 'unknown'
    const model = this.resolveModel(config, tier)
    if (!model) return 'unknown'
    const adapter = model.adapter.toLowerCase()
    if (adapter === 'anthropic') return 'anthropic'
    if (adapter === 'openai-compatible' || adapter === 'openai' || adapter === 'volcengine') {
      return 'openai-compatible'
    }
    return 'unknown'
  }

  private wrapIOPort(
    gateway: IModelGateway,
    runId: string,
    cursor?: CausalCursor,
    trustedProvider?: TrustedProviderFamily | 'unknown',
    run?: SessionRun,
  ): IIOPort {
    const base = new DefaultIOPort(gateway)
    return this.eventStore
      ? new RecordingIOPort(
          base,
          this.eventStore,
          runId,
          undefined,
          this.traceObjectStore ?? undefined,
          cursor,
          trustedProvider,
          run?.eventIds,
        )
      : base
  }

  private buildMakeChildPort(): MakeChildPort | undefined {
    if (!this.eventStore) return undefined
    const eventStore = this.eventStore
    const objectStore = this.traceObjectStore ?? undefined
    return async (childRunId, childConfig, start, eventIds) => {
      const gw     = this.resolveGateway(childConfig)
      const cursor = new CausalCursor()
      const trusted = this.trustedProviderFamily(childConfig)
      const port   = new RecordingIOPort(
        new DefaultIOPort(gw),
        eventStore,
        childRunId,
        undefined,
        objectStore,
        cursor,
        trusted,
        eventIds,
      )
      await port.attach(start)
      return { port, finish: (c) => port.detach(c), cursor }
    }
  }

  registerTool(tool: ToolDefinition): void {
    this.extraTools.push(tool)
  }

  /**
   * Opt-in load of milkie's built-in/standard agents (package-root `agents/`).
   * Also registers the read-Trace tools those agents depend on (when an
   * eventStore is present). Same-id agents loaded afterwards override these.
   */
  loadStandardAgents(): string[] {
    if (this.eventStore) {
      for (const t of makeTraceTools(this.eventStore, this.traceObjectStore ?? undefined)) {
        this.registerTool(t)
      }
    }
    const dir = path.join(__dirname, '..', '..', 'agents')   // src/runtime & dist/runtime both → package-root/agents
    if (!fs.existsSync(dir)) return []
    const loaded: string[] = []
    for (const f of fs.readdirSync(dir)) {
      if (f.endsWith('.md')) loaded.push(this.loadAgentFile(path.join(dir, f)).agentId)
    }
    return loaded
  }

  loadAgentFile(filePath: string): AgentConfig {
    const raw   = fs.readFileSync(filePath, 'utf-8')
    const { data, content } = matter(raw)
    const config = this.parseConfig(data, content.trim())
    this.agents.set(config.agentId, config)
    return config
  }

  registerAgent(config: AgentConfig): void {
    this.agents.set(config.agentId, config)
  }

  getAgent(agentId: string): AgentConfig | undefined {
    return this.agents.get(agentId)
  }

  listAgents(): string[] {
    return Array.from(this.agents.keys())
  }

  /**
   * #124: one-shot LLM completion that bypasses the FSM — no agent run, no event
   * log. Resolves the agent's own gateway/model (the only place model config
   * lives) and calls it directly, mirroring DefaultIOPort.invokeLLM: streaming +
   * aggregation when `onEvent` is provided, a single non-streaming call when not.
   * Exposed over HTTP as serve's `POST /llm` (alfred's `call_llm` equivalent).
   */
  async complete(
    agentId: string,
    request: { system?: string; messages: Message[]; tier?: string; temperature?: number },
    onEvent?: (e: ModelEvent) => void,
  ): Promise<ModelResponse> {
    const config = this.agents.get(agentId)
    if (!config) {
      throw new Error(`Agent not found: "${agentId}". Call registerAgent() or loadAgentFile() first.`)
    }
    const gateway = this.resolveGateway(config, request.tier)
    const req: ModelRequest = {
      model:       this.resolveModel(config, request.tier)?.model ?? '',
      system:      request.system,
      messages:    request.messages,
      temperature: request.temperature,
    }
    // #236: public model entry shares DefaultIOPort capability fail-closed gate.
    return new DefaultIOPort(gateway).invokeLLM(req, onEvent ? { onEvent } : undefined)
  }

  /**
   * Load every agent declared in a manifest file (`.milkie/agents.json`).
   *
   * Manifest schema:
   *   { "agents": [ { "id": "...", "file": "<path relative to manifest>" } ] }
   *
   * Each entry's `file` is resolved relative to the manifest's own location;
   * each is loaded via `loadAgentFile()`. Returns the ids successfully loaded
   * and the ids skipped with reasons (duplicates, missing files,
   * frontmatter `agentId` mismatch).
   *
   * See `docs/superpowers/specs/2026-05-24-agent-registration-design.md`.
   */
  async loadManifest(manifestPath?: string): Promise<{
    loaded:  string[],
    skipped: { id: string, reason: string }[],
  }> {
    const resolvedPath = manifestPath ?? this.findManifestUpward(process.cwd())
    if (!resolvedPath) {
      return { loaded: [], skipped: [] }
    }
    const raw = fs.readFileSync(resolvedPath, 'utf-8')
    const manifest = JSON.parse(raw) as { agents: Array<{ id: string, file: string }> }
    const manifestDir = path.dirname(resolvedPath)
    const loaded:  string[] = []
    const skipped: { id: string, reason: string }[] = []
    const seen = new Set<string>()
    for (const entry of manifest.agents) {
      if (seen.has(entry.id)) {
        skipped.push({ id: entry.id, reason: 'duplicate id in manifest' })
        continue
      }
      seen.add(entry.id)
      const agentPath = path.resolve(manifestDir, entry.file)
      let config: AgentConfig
      try {
        config = this.loadAgentFile(agentPath)
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err)
        skipped.push({ id: entry.id, reason })
        continue
      }
      if (config.agentId !== entry.id) {
        // loadAgentFile registered under the frontmatter id; revert it
        this.agents.delete(config.agentId)
        skipped.push({
          id: entry.id,
          reason: `agentId mismatch: manifest "${entry.id}" vs frontmatter "${config.agentId}"`,
        })
        continue
      }
      loaded.push(entry.id)
    }
    return { loaded, skipped }
  }

  private findManifestUpward(startDir: string): string | undefined {
    let dir = startDir
    while (true) {
      const candidate = path.join(dir, '.milkie', 'agents.json')
      if (fs.existsSync(candidate)) return candidate
      const parent = path.dirname(dir)
      if (parent === dir) return undefined
      dir = parent
    }
  }

  async invoke(request: AgentInvokeRequest, observer?: RunObserver): Promise<AgentResult> {
    return this.executeSession(request.contextId ?? uuid(), request, observer)
  }

  /** Resume from the published checkpoint selected by admission itself. */
  async resumeContext(
    contextId: string,
    options: Partial<Pick<AgentInvokeRequest, 'agentId' | 'goal' | 'input' | 'control' | 'onModelEvent'>> & RunObserver = {},
  ): Promise<AgentResult> {
    return this.executeSession(contextId, { ...options, input: options.input ?? '' }, options, { id: `context:${contextId}:checkpoint:latest` })
  }

  async resume(
    checkpointId: string,
    agentId: string,
    goal: string,
    input: string,
    opts?: Pick<AgentInvokeRequest, 'onModelEvent' | 'control'> & RunObserver,
  ): Promise<AgentResult> {
    const alias = /^context:(.+):checkpoint(?::latest)?$/.exec(checkpointId)
    // The old run-key form is more specific than a context alias.
    const legacyRunId = checkpointId.match(alias ? /:run:([^:]+):checkpoint(?::latest)?$/ : /:run:([^:]+):checkpoint(?:$|:)/)?.[1]
    if (alias && !legacyRunId) return this.resumeContext(alias[1]!, { ...opts, agentId, goal, input })
    const checkpoint = await this.resolveCheckpoint(checkpointId, legacyRunId)
    if (!checkpoint) throw sessionError('CHECKPOINT_NOT_FOUND', `Checkpoint not found: "${checkpointId}"`)
    return this.executeSession(checkpoint.meta.contextId ?? uuid(), { ...opts, agentId, goal, input }, opts, { id: checkpointId, checkpoint })
  }

  private async executeSession(
    contextId: string,
    request: Omit<AgentInvokeRequest, 'agentId' | 'goal'> & { agentId?: string; goal?: string },
    observer?: RunObserver,
    resume?: { id: string; checkpoint?: AgentCheckpoint },
  ): Promise<AgentResult> {
    resolveIOInvocationControl(request.control)
    const agentRunId = uuid()
    const { operation, latest } = await this.sessions.acquire(contextId, {
      kind: 'run', runId: agentRunId, traced: !!this.eventStore,
    })
    const run = new SessionRun(this.sessions, operation, latest)
    try {
      const checkpoint = resume?.checkpoint ?? await this.readReference(latest)
      if (resume && !checkpoint) throw sessionError('CHECKPOINT_NOT_FOUND', `Checkpoint not found: "${resume.id}"`)
      return await this.runAdmitted(
        run, { ...request, agentId: request.agentId ?? checkpoint!.meta.agentId, goal: request.goal ?? checkpoint!.goal },
        checkpoint, !!resume, observer,
      )
    } finally {
      await run.finish()
    }
  }

  private async runAdmitted(
    run: SessionRun, request: AgentInvokeRequest, restoredCheckpoint: AgentCheckpoint | null,
    resuming: boolean, observer?: RunObserver,
  ): Promise<AgentResult> {
    const { contextId, runId: agentRunId } = run.operation as SessionOperation & { runId: string }
    const config = this.agents.get(request.agentId)
    if (!config) {
      throw new Error(`Agent not found: "${request.agentId}". Call registerAgent() or loadAgentFile() first.`)
    }

    const gateway = this.resolveGateway(config)
    const previousRunId = resuming ? restoredCheckpoint?.meta.agentRunId : run.latest?.runId
    const traceId = resuming ? restoredCheckpoint?.meta.traceId || undefined : undefined
    const runtimeConfig = { ...config, model: this.resolveModel(config) }
    const childRecorderFactory = this.trajectoryStore
      ? (childConfig: AgentConfig, childContextId: string, childTraceId: string) =>
        this.trajectoryStore!.makeRecorder({
          agentRunId,
          contextId: childContextId,
          agentId: childConfig.agentId,
          traceId: childTraceId,
          resolvedManifest: this.buildResolvedManifest(childConfig),
        })
      : undefined
    const recorder = this.trajectoryStore
      ? this.trajectoryStore.makeRecorder({
        agentRunId,
        contextId,
        agentId: config.agentId,
        ...(traceId ? { traceId } : {}),
        resolvedManifest: this.buildResolvedManifest(config),
      })
      : new InMemoryRecorder(traceId, config.agentId)

    const causalCursor = new CausalCursor()
    const ioPort = this.wrapIOPort(gateway, agentRunId, causalCursor, this.trustedProviderFamily(config), run)
    const makeChildPort = this.buildMakeChildPort()

    // #83: snapshot this context's persistent vars at invoke entry (next-invoke visibility).
    const sessionVariables = resuming ? undefined : await this.listContextVars(contextId)
    // #146: snapshot delivered projections at invoke entry; later attaches are
    // visible on the next invoke, matching #83's isolation semantics.
    const externalProjections = resuming ? undefined : await this.listContextProjections(contextId)

    const runtime = new AgentRunExecutor({
      config: runtimeConfig,
      goal:            request.goal,
      input:           request.input,
      variables:       request.variables,  // #82: per-turn variables → turn-context region
      sessionVariables,                    // #83: persistent session vars → session-context region
      externalProjections,                 // #146: external delivered reports → external-context region
      contextId,
      agentRunId,
      stateStore:      this.stateStore,
      [nativeSession]: { run },
      recorder,
      ioPort,
      eventStore:      this.eventStore ?? undefined,
      traceObjectStore: this.traceObjectStore ?? undefined,
      extraTools:      this.extraTools,
      subAgentConfigs: this.agents,
      childRecorderFactory,
      makeChildPort,
      causalCursor,
      ...(previousRunId ? { previousRunId } : {}),
      ...(request.onModelEvent ? { onModelEvent: request.onModelEvent } : {}),
      ...(request.control ? { control: request.control } : {}),
      invokeDeliverablesSpecified: Object.prototype.hasOwnProperty.call(request, 'deliverables'),
      ...(Object.prototype.hasOwnProperty.call(request, 'deliverables')
        ? { invokeDeliverables: request.deliverables }
        : {}),
    })

    if (restoredCheckpoint) {
      await runtime.loadCheckpoint(restoredCheckpoint)
    }

    const rec = ioPort instanceof RecordingIOPort ? ioPort : null
    observer?.onRunAdmitted?.(agentRunId)
    if (rec) await run.confirmTrace(() => rec.attach({
      agentId:   config.agentId,
      goal:      request.goal,
      input:     request.input,
      contextId,
      ...(previousRunId ? { previousRunId } : {}),
      ...(resuming && restoredCheckpoint?.checkpointId ? { resumedFromCheckpointId: restoredCheckpoint.checkpointId } : {}),
      // #235: audit-only summary of the effective built-in set for this run.
      builtinTools: [...runtime.getEffectiveBuiltinTools()].sort(),
    }))

    // #79：每 invoke 一条服务日志 wide event（边界汇总，设计 §5）。
    // turns/token 不在 AgentResult 上，token 已由 LoggingGateway 按调用记录。
    const invokeLog = this.log.child({ mod: 'runtime', runId: agentRunId, contextId })
    const invokeStartedAt = Date.now()
    let result: AgentResult
    try {
      result = await runtime.run(request.input)
    } catch (err) {
      if (rec) await run.confirmTrace(() => rec.detach({ status: 'error', error: err instanceof Error ? err.message : String(err) }))
      invokeLog.error({ agentId: config.agentId, durationMs: Date.now() - invokeStartedAt, err }, 'invoke failed')
      throw err
    }
    if (rec) await run.confirmTrace(() => rec.detach(completedPayload(result)))
    invokeLog.info({ agentId: config.agentId, durationMs: Date.now() - invokeStartedAt, status: result.status }, 'invoke completed')
    return result
  }

  private async readReference(ref?: CheckpointReference): Promise<AgentCheckpoint | null> {
    if (!ref) return null
    let checkpoint: AgentCheckpoint | null = null
    if ('legacyKey' in ref) {
      checkpoint = await this.stateStore.get(ref.legacyKey) as AgentCheckpoint | null
    } else if (this.eventStore) {
      const events = await this.eventStore.readByRunId(ref.runId)
      checkpoint = 'eventId' in ref
        ? checkpointFromEvents(events.filter(e => e.id === ref.eventId))
        : checkpointFromEvents(events, ref.checkpointId)
    }
    if (!checkpoint) throw sessionError('SESSION_STATE_UNKNOWN', `Published checkpoint for run ${ref.runId} is unavailable`)
    return checkpoint
  }

  private async legacyReference(contextId: string): Promise<CheckpointReference | undefined> {
    const runId = await this.stateStore.get(`context:${contextId}:checkpoint-run:latest`) as string | undefined
    if (runId && this.eventStore) {
      const selected = (await this.eventStore.readByRunId(runId)).reverse().find(e => e.type === 'agent.checkpoint')
      if (selected) {
        const cp = checkpointFromEvents([selected])
        return cp?.checkpointId ? { runId, checkpointId: cp.checkpointId } : { runId, eventId: selected.id }
      }
    }
    const legacyKey = `context:${contextId}:checkpoint:latest`
    const checkpoint = await this.stateStore.get(legacyKey) as AgentCheckpoint | undefined
    if (checkpoint) return { runId: checkpoint.meta.agentRunId, legacyKey }
    return undefined
  }

  private async publishedReference(contextId: string): Promise<CheckpointReference | undefined> {
    return await this.sessions.isReady() ? (await this.sessions.read(contextId))?.latest : this.legacyReference(contextId)
  }

  /** Offline only: the host must stop legacy writers before switching domains. */
  async migrateSessions(options: { confirmedStopped: boolean; opaqueTraceVerified?: boolean }): Promise<{ migrated: boolean }> {
    if (options.confirmedStopped !== true) throw sessionError('SESSION_MIGRATION_REQUIRED', 'Stop all legacy writers before migrating')
    if (!await this.sessions.beginMigration()) return { migrated: false }
    const events = this.eventStore
    if (events && !events.listRunIds && !options.opaqueTraceVerified) {
      throw sessionError('SESSION_MIGRATION_REQUIRED', 'The host must verify the unenumerable legacy event domain offline')
    }
    if (events?.listRunIds) {
      for (const runId of await events.listRunIds()) {
        const trace = await events.readByRunId(runId)
        const starts = trace.filter(event => event.type === 'agent.run.started')
        const terminals = trace.filter(event => event.type === 'agent.run.completed')
        // Original v1 could import the identical events more than once.
        const byId = new Map<string, Event>()
        for (const event of trace) {
          const prior = byId.get(event.id)
          if (prior) isNewEvent([prior], event)
          else byId.set(event.id, event)
        }
        const start = starts[0]
        const payload = start?.payload as AgentRunStartedPayload | undefined
        if (!start || !payload?.contextId || starts.some(e => e.id !== start.id) || terminals.some(e => e.id !== terminals[0]?.id)
          || trace.some(e => e.runId !== runId)) {
          throw sessionError('SESSION_MIGRATION_REQUIRED', `Verify ambiguous legacy trace ${runId} before switching`)
        }
        if (!payload.parentId && !terminals.length) {
          if (!isManagedRunEventStore(events)) {
            throw sessionError('SESSION_EVENT_STORE_UNSUPPORTED', `Cannot reconcile legacy trace ${runId} atomically`)
          }
          await events.appendManagedTerminal(abandonedEvent(runId, `migration:${start.id}`, start.timestamp), start.id)
        }
        if (!payload.parentId && isCrashSafeEventStore(events)) await events.confirmRunDurable(runId)
      }
    }

    const contexts = new Set<string>()
    for (const { key } of await this.sessions.legacyKeys()) {
      const match = /^context:(.+):(?:checkpoint-run|checkpoint):latest$/.exec(key)
      if (match) contexts.add(match[1]!)
    }
    for (const contextId of contexts) {
      const latest = await this.legacyReference(contextId)
      if (!latest) throw sessionError('SESSION_MIGRATION_REQUIRED', `Verify the missing legacy checkpoint for session ${contextId}`)
      await this.sessions.migrateReference(contextId, latest)
    }
    await this.sessions.finishMigration()
    return { migrated: true }
  }

  /** Trusted host only. The host attests to stop and checks external effects. */
  async reconcileSession(target: SessionOperationTarget & { actor: string; reason: string; confirmedStopped: boolean }): Promise<{
    status: 'released' | 'already_released' | 'operation_mismatch' | 'insufficient_evidence'
    audit?: RecoveryAudit
  }> {
    if (target.confirmedStopped !== true || !target.actor?.trim() || !target.reason?.trim()) {
      return { status: 'insufficient_evidence' }
    }
    const recovery = await this.sessions.beginRecovery(target, target.actor, target.reason)
    if (!recovery) return { status: 'operation_mismatch' }
    const { operation, audit } = recovery
    if (!operation) return { status: 'already_released', audit }
    let terminal: NonNullable<RecoveryAudit['terminal']> = 'not_recorded'
    const { runId, startedEventId, terminalEventId } = operation
    const events = this.eventStore
    if (events && runId && startedEventId && terminalEventId && isManagedRunEventStore(events)
      && (await events.readByRunId(runId)).some(e => e.id === startedEventId && e.type === 'agent.run.started')) {
      const result = await events.appendManagedTerminal(abandonedEvent(runId, terminalEventId, audit.requestedAt), startedEventId)
      if (result !== 'no_started') {
        const saved = (await events.readByRunId(runId)).find(e => e.id === terminalEventId && e.type === 'agent.run.completed')
        if (!saved) throw sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm the recovered terminal event')
        terminal = (saved.payload as { error?: { code?: string } }).error?.code === 'RUN_ABANDONED' ? 'abandoned' : 'existing'
        if (isCrashSafeEventStore(events)) await events.confirmRunDurable(runId)
      }
    }
    const status = await this.sessions.completeRecovery(target, terminal)
    return status === 'operation_mismatch' ? { status } : { status, audit: await this.sessions.getRecoveryAudit(target) }
  }

  /**
   * #73: resolve a checkpoint from the event log (single source of truth) for a
   * checkpointId key. Context aliases are handled by admission; exact IDs do
   * not consult the latest pointer. Retain the old run and blob key formats.
   */
  private async resolveCheckpoint(checkpointId: string, legacyRunId?: string): Promise<AgentCheckpoint | null> {
    if (checkpointId.startsWith('checkpoint:v1:')) {
      const match = /^checkpoint:v1:([^:]+):([^:]+)$/.exec(checkpointId)
      if (!match || !this.eventStore) return null
      let runId: string
      try { runId = decodeURIComponent(match[1]!) } catch { return null }
      if (!runId || runId.includes('/') || runId.includes('\\') || runId.includes('\0') || runId === '.' || runId === '..') return null
      return checkpointFromEvents(await this.eventStore.readByRunId(runId), checkpointId)
    }
    if (legacyRunId && this.eventStore) {
      if (/[/\\\0]/.test(legacyRunId) || legacyRunId === '.' || legacyRunId === '..') return null
      const cp = checkpointFromEvents(await this.eventStore.readByRunId(legacyRunId))
      if (cp) return cp
    }
    return (await this.stateStore.get(checkpointId) as AgentCheckpoint | null) ?? null
  }

  /**
   * Re-run a recorded agent run from its event log. Every IIOPort method
   * (LLM, tool, port.now, port.uuid) is served from the event-derived
   * CacheIndex — no live calls. Replay is byte-identical for any value
   * the agent observes through the port: paired req/resp matched by
   * canonical request hash for LLM/tool, position-FIFO for clock/uuid.
   *
   * Strict P-wide divergence:
   *  - over-consume on any queue → ReplayDivergenceError immediately
   *  - under-consume on any queue at replay tail → ReplayDivergenceError
   *
   * Constraints:
   *  - Requires this Milkie has an eventStore configured
   *  - Requires this Milkie has the original agentId registered
   *  - Throws ReplayError on structural failures (missing run, missing
   *    lifecycle event, unknown agentId)
   *  - Throws ReplayDivergenceError on any LLM/tool/clock/uuid divergence
   */
  async replay(runId: string): Promise<AgentResult> {
    if (!this.eventStore) {
      throw new ReplayError('Milkie has no eventStore; cannot replay')
    }

    const events = await this.eventStore.readByRunId(runId)
    const snapshot = extractRunSnapshot(events)

    const config = this.agents.get(snapshot.agentId)
    if (!config) {
      throw new ReplayError(`agentId "${snapshot.agentId}" not registered on this Milkie instance`)
    }

    // #237: recorded cancel/deadline terminals are lifecycle outcomes, not live
    // control. Project them without re-arming wall-clock deadline or live I/O.
    const recordedStop = snapshot.stopReason === 'deadline' || snapshot.stopReason === 'cancelled'
      || snapshot.stopCode === 'RUN_DEADLINE_EXCEEDED' || snapshot.stopCode === 'RUN_CANCELLED'
    const recordedTerminalError = snapshot.terminalError
    const recordedErrorCode =
      recordedTerminalError
      && typeof recordedTerminalError === 'object'
      && 'code' in recordedTerminalError
        ? recordedTerminalError.code
        : undefined
    if (
      recordedStop
      || recordedErrorCode === 'RUN_CANCELLED'
      || recordedErrorCode === 'RUN_DEADLINE_EXCEEDED'
    ) {
      const code = snapshot.stopCode
        ?? (recordedErrorCode === 'RUN_DEADLINE_EXCEEDED' || recordedErrorCode === 'RUN_CANCELLED'
          ? recordedErrorCode
          : snapshot.stopReason === 'deadline' ? 'RUN_DEADLINE_EXCEEDED' : 'RUN_CANCELLED')
      const message = typeof recordedTerminalError === 'object' && recordedTerminalError && 'message' in recordedTerminalError
        ? String(recordedTerminalError.message)
        : code === 'RUN_DEADLINE_EXCEEDED'
          ? 'Run deadline exceeded'
          : 'Run cancelled by caller'
      const cancelled = code === 'RUN_CANCELLED' || code === 'IO_CANCELLED'
      return {
        agentRunId: runId,
        contextId:  snapshot.contextId,
        output:     snapshot.lastTextOutput ?? message,
        status:     cancelled ? 'interrupted' : 'completed',
        stopReason: cancelled ? 'cancelled' : 'deadline',
        stopCode:   code,
        partial:    true,
        artifacts:  [],
      }
    }

    const cache  = CacheIndex.fromEvents(events)
    const inner  = new DefaultIOPort(this.resolveGateway(config))
    const ioPort = new ReplayingIOPort(cache, inner)

    const recorder = new InMemoryRecorder(undefined, config.agentId)

    // Capture any ReplayDivergenceError thrown by the ioPort so we can
    // re-throw it after AgentRunExecutor.run() returns (run() swallows all
    // errors into status:'error' results).
    let divergenceError: ReplayDivergenceError | undefined

    const proxyPort: IIOPort = {
      async invokeLLM(req, options) {
        const control = resolveIOInvocationControl(options?.control)
        const resolvedOptions = control ? { ...options, control } : options
        try {
          return await ioPort.invokeLLM(req, resolvedOptions)
        } catch (err) {
          if (err instanceof ReplayDivergenceError) divergenceError = err
          throw err
        }
      },
      async invokeTool(name, input, execute, opts) {
        const control = resolveIOInvocationControl(opts?.control)
        const resolvedOptions = control ? { ...opts, control } : opts
        try {
          return await ioPort.invokeTool(name, input, execute, resolvedOptions)
        } catch (err) {
          if (err instanceof ReplayDivergenceError) divergenceError = err
          throw err
        }
      },
      now: () => {
        try { return ioPort.now() }
        catch (err) {
          if (err instanceof ReplayDivergenceError) divergenceError = err
          throw err
        }
      },
      nowSample: () => {
        try { return ioPort.nowSample?.() ?? 0 }
        catch (err) {
          if (err instanceof ReplayDivergenceError) divergenceError = err
          throw err
        }
      },
      uuid: () => {
        try { return ioPort.uuid() }
        catch (err) {
          if (err instanceof ReplayDivergenceError) divergenceError = err
          throw err
        }
      },
    }

    const replayRuntimeConfig = { ...config, model: this.resolveModel(config) }
    const runtime = new AgentRunExecutor({
      config: replayRuntimeConfig,
      goal:            snapshot.goal,
      input:           snapshot.input,
      contextId:       snapshot.contextId,
      agentRunId:      runId,
      parentId:        snapshot.parentId,
      previousRunId:   snapshot.previousRunId,
      [nativeSession]: { replay: true },
      stateStore:      new MemoryStore(),  // ephemeral
      recorder,
      ioPort:          proxyPort,            // NOT wrapped — replay writes no events
      extraTools:      this.extraTools,
      subAgentConfigs: this.agents,
      childRecorderFactory: undefined,
      // SPIKE(#73): recorded WM snapshots (one per tool call) → replay restores
      // tool-written working memory the handler (not re-run) would have produced.
      replayWmSnapshots: events
        .filter(e => e.type === 'wm.mutated')
        .map(e => (e.payload as { snapshot: unknown }).snapshot),
      // #257: consume applied/rejected budget decisions in trace order. This
      // preserves strict I/O replay before a later pre-request rejection.
      // Legacy traces have no decisions and keep their original request shape.
      replayContextBudgetDecisions: events.flatMap<ContextBudgetReplayDecision>(event => {
        if (event.type === 'context.budget.applied') {
          return [{ kind: 'applied' as const, report: event.payload as ContextBudgetReport }]
        }
        if (event.type === 'context.budget.rejected') {
          return [{ kind: 'rejected' as const, error: event.payload as ContextBudgetErrorEnvelope }]
        }
        return []
      }),
    })

    if (snapshot.resumedFromCheckpointId) {
      const sourceEvents = snapshot.previousRunId
        ? await this.eventStore.readByRunId(snapshot.previousRunId) : []
      const checkpoint = checkpointFromEvents(sourceEvents, snapshot.resumedFromCheckpointId)
      if (!checkpoint) throw new ReplayError('resume source checkpoint is missing')
      await runtime.loadCheckpoint(checkpoint)
    }

    const result = await runtime.run(snapshot.input)
    if (divergenceError) throw divergenceError

    // P-wide strict under-consume check: any recorded event the replay
    // failed to consume signals divergence (the run took a different path
    // than recording, or recording captured events the runtime no longer
    // emits). Check all four queues.
    const remaining = cache.remaining()
    for (const kind of ['clock', 'uuid', 'llm', 'tool'] as const) {
      const n = remaining[kind]
      if (n > 0) {
        throw new ReplayDivergenceError(
          kind, '',
          `${n} ${kind} event(s) unconsumed after replay completed`,
          []
        )
      }
    }
    return result
  }

  // ---- #84: portable session export/import ----
  // The event log is the source of truth (#73): export bundles the run-tree's
  // events (latest checkpointed run + sub-agent descendants) plus the context's
  // persistent vars (#83) under a versioned manifest. Import re-injects them into
  // this instance so `invoke({ contextId })` continues with prior history.

  /**
   * Export a context's session as a portable, serialisable snapshot.
   * Requires an eventStore (events are the payload). Throws when the context has
   * no checkpointed run to export.
   */
  async exportSession(contextId: string): Promise<PortableSession> {
    if (!this.eventStore) {
      throw new Error('Milkie has no eventStore; cannot export a portable session')
    }
    const reference = await this.publishedReference(contextId)
    if (!reference || 'legacyKey' in reference) {
      throw new Error(`No session to export for contextId "${contextId}"`)
    }
    const latestRunId = reference.runId
    const { checkpoint, latestCheckpointId, events, rootCheckpointTail } = projectPortableRunTree(
      await collectRunTree(this.eventStore, latestRunId), reference,
    )

    return {
      manifest: {
        schemaVersion: PORTABLE_SESSION_SCHEMA_VERSION,
        contextId,
        agentId: checkpoint.meta.agentId,
        latestRunId,
        ...(latestCheckpointId ? { latestCheckpointId } : {}),
        exportedAt: Date.now(),
      },
      events,
      ...(rootCheckpointTail ? { rootCheckpointTail } : {}),
      variables: await this.listContextVars(contextId),
    }
  }

  /**
   * Import a portable session into this instance: append its run-tree events
   * into the eventStore, install the context→run routing pointer, and restore
   * its persistent vars. Afterwards `invoke({ contextId })` continues the
   * conversation with the prior history. Returns the contextId now installed.
   */
  async importSession(
    session: PortableSession,
    options: { expectedLatestRunId?: string } = {},
  ): Promise<{ contextId: string }> {
    if (!this.eventStore) {
      throw new Error('Milkie has no eventStore; cannot import a portable session')
    }
    const { contextId, reference, events, variables } = preparePortableSession(session)
    const eventStore = this.eventStore
    if (!isIdempotentEventStore(eventStore)) {
      throw sessionError('SESSION_EVENT_STORE_UNSUPPORTED', 'Portable session import requires idempotent event append')
    }
    const { operation, latest } = await this.sessions.acquire(contextId, { kind: 'import', ...options })
    const run = new SessionRun(this.sessions, operation, latest)
    try {
      for (const event of events) await eventStore.appendIfAbsent(event)
      if (isCrashSafeEventStore(eventStore)) {
        for (const runId of new Set(events.map(event => event.runId))) await eventStore.confirmRunDurable(runId)
      }
      await this.readReference(reference)
      try {
        const writes = Object.entries(variables).map(([name, value]) => ({ key: this.varKey(contextId, name), value }))
        if (!await this.sessions.publish(operation, latest, reference, writes)) {
          throw sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm portable session publication')
        }
      } catch (err) {
        run.retain()
        throw err
      }
      return { contextId }
    } finally {
      await run.finish()
    }
  }

  /**
   * #128: the full per-message transcript of a whole session — every run/turn
   * under `contextId`, tool chains intact, in turn order. Unlike exportSession's
   * forward state snapshot, this walks each run's event log (the only place the
   * inter-turn-dropped tool chain survives) and concatenates the per-run
   * projections. Throws when the context has no runs.
   *
   * The session's runs are enumerated from the event log itself: start at the
   * latest published run and walk backwards via each run's
   * `agent.run.started.previousRunId`. This needs no separate, non-atomic
   * by-context index, so it survives export/import (the latest pointer is the only
   * thing import must set, which it already does) and has no concurrent-append
   * lost-update. The walk stops where events are absent (e.g. an imported session
   * carries only the latest run-tree), degrading gracefully rather than failing.
   */
  async getSessionHistory(contextId: string): Promise<Message[]> {
    if (!this.eventStore) {
      throw new Error('Milkie has no eventStore; cannot read session history')
    }
    const latest = (await this.publishedReference(contextId))?.runId
    if (!latest) {
      throw new Error(`No session for contextId "${contextId}"`)
    }

    // Walk the run chain newest→oldest, collecting each run's events, then reverse
    // to chronological order. Guard against cycles and missing runs.
    const chain: Event[][] = []
    const seen = new Set<string>()
    let runId: string | undefined = latest
    while (runId && !seen.has(runId)) {
      seen.add(runId)
      const events = await this.eventStore.readByRunId(runId)
      if (events.length === 0) break
      chain.push(events)
      const started = events.find(e => e.type === 'agent.run.started')
      runId = (started?.payload as AgentRunStartedPayload | undefined)?.previousRunId
    }

    const messages: Message[] = []
    for (const events of chain.reverse()) {
      messages.push(...runEventsToMessages(events))
    }
    return messages
  }

  async interrupt(contextId: string): Promise<void> {
    await this.requestInterrupt(contextId)
  }

  async requestInterrupt(contextId: string): Promise<'signaled' | 'no_active_run'> {
    return this.sessions.requestInterrupt(contextId)
  }

  async interruptRun(contextId: string, runId: string, options?: { operationId?: string }): Promise<'signaled' | 'no_active_run'> {
    return this.sessions.requestInterrupt(contextId, { runId, operationId: options?.operationId })
  }

  /**
   * #137: read-only run-state query for a context. Projects the latest
   * checkpoint (event-sourced, via resolveCheckpoint) and reports whether the
   * context is interrupt-paused and resumable — letting an external provider
   * decide resume-vs-stop without driving a turn. A completed or never-run
   * context is not paused (`paused` ⇔ FSM stopped in the reserved `paused` state).
   */
  async getContextState(contextId: string): Promise<ContextRunState> {
    const state = await this.sessions.read(contextId)
    const activeOperation = this.sessions.active(state)
    const latestCheckpoint = state?.latest
    const interruptSignaled = activeOperation?.interruptRequested === true
    const checkpoint = await this.readReference(state || await this.sessions.isReady() ? latestCheckpoint : await this.legacyReference(contextId))
    const views = { contextId, interruptSignaled, ...(activeOperation && { activeOperation }), ...(latestCheckpoint && { latestCheckpoint }) }
    if (!checkpoint) {
      return { ...views, exists: false, paused: false, resumable: false, currentState: null }
    }
    // #175 §8/D7: read lifecycle via the v1/v2 seam, not checkpoint.fsm. Keep the
    // external `currentState: 'paused'` string for a suspended context (the
    // documented resumable signal) so this surface is stable across v1/v2.
    const lc = readCheckpointLifecycle(checkpoint)
    const currentState = lc.suspended ? 'paused' : lc.status
    return { ...views, exists: true, paused: lc.suspended, resumable: lc.suspended, currentState }
  }

  // ---- #83: session context variables (key contract: context:{id}:var:{name}) ----
  // Storage handles JSON (de)serialization; this layer only namespaces keys.
  // The `:var:` segment keeps these isolated from checkpoint/interrupt/children keys.

  private varKey(contextId: string, name: string): string {
    return `context:${contextId}:var:${name}`
  }

  async getContextVar(contextId: string, name: string): Promise<JSONValue | undefined> {
    return (await this.stateStore.get(this.varKey(contextId, name))) as JSONValue | undefined
  }

  async setContextVar(contextId: string, name: string, value: JSONValue, ttl?: number): Promise<void> {
    await this.stateStore.set(this.varKey(contextId, name), value, ttl)
  }

  async deleteContextVar(contextId: string, name: string): Promise<void> {
    await this.stateStore.delete(this.varKey(contextId, name))
  }

  async listContextVars(contextId: string): Promise<Record<string, JSONValue>> {
    const prefix = `context:${contextId}:var:`
    const entries = await this.stateStore.list(prefix)
    const out: Record<string, JSONValue> = {}
    for (const { key, value } of entries) {
      out[key.slice(prefix.length)] = value as JSONValue
    }
    return out
  }

  // ---- #146: delivered external context projections ----

  private projectionPrefix(contextId: string): string {
    return `context:${contextId}:projection:`
  }

  private projectionKey(contextId: string, sourceRunId: string): string {
    return `${this.projectionPrefix(contextId)}${sourceRunId}`
  }

  async attachProjection(contextId: string, request: AttachProjectionRequest): Promise<ContextProjection> {
    if (!request.sourceRunId) throw new Error('sourceRunId is required')
    if (!request.displayText) throw new Error('displayText is required')
    if (request.bound?.maxCount !== undefined && request.bound.maxCount < 1) {
      throw new Error('bound.maxCount must be at least 1')
    }

    const projection: ContextProjection = {
      sourceRunId: request.sourceRunId,
      ...(request.sourceContextId ? { sourceContextId: request.sourceContextId } : {}),
      displayText: request.displayText,
      ...(request.summary ? { summary: request.summary } : {}),
      deliveredAt: request.deliveredAt ?? Date.now(),
      attachedAt:  Date.now(),
    }

    await this.stateStore.set(
      this.projectionKey(contextId, request.sourceRunId),
      projection,
      request.bound?.ttl,
    )

    await this.trimContextProjections(contextId, request.bound?.maxCount ?? 5)
    return projection
  }

  async listContextProjections(contextId: string): Promise<ContextProjection[]> {
    const entries = await this.stateStore.list(this.projectionPrefix(contextId))
    return entries
      .map(e => e.value as ContextProjection)
      .sort(byProjectionTime)
  }

  private async trimContextProjections(contextId: string, maxCount: number): Promise<void> {
    if (maxCount < 1) return
    const entries = await this.stateStore.list(this.projectionPrefix(contextId))
    const sorted = entries
      .map(e => ({ key: e.key, value: e.value as ContextProjection }))
      .sort((a, b) => byProjectionTime(a.value, b.value))
    const excess = sorted.length - maxCount
    if (excess <= 0) return
    for (const item of sorted.slice(0, excess)) {
      await this.stateStore.delete(item.key)
    }
  }

  private buildResolvedManifest(config: AgentConfig): ResolvedManifest {
    const tools: Record<string, { version: string }> = {}
    for (const tool of this.extraTools) {
      tools[tool.name] = { version: 'local' }
    }

    const subAgents: Record<string, { version: string }> = {}
    for (const [agentId, pinnedVersion] of Object.entries(config.subAgents ?? {})) {
      const resolved = this.agents.get(agentId)
      subAgents[agentId] = { version: resolved?.version ?? pinnedVersion }
    }

    return {
      agentId:      config.agentId,
      agentVersion: config.version,
      model: config.model ? {
        provider: config.model.provider,
        model:    config.model.model,
        adapter:  config.model.adapter,
        baseUrl:  config.model.baseUrl,
      } : undefined,
      tools,
      toolboxes: Object.fromEntries(
        Object.entries(config.toolboxes ?? {}).map(([name, version]) => [name, { version }]),
      ),
      skills: Object.fromEntries(
        Object.entries(config.skills ?? {}).map(([name, version]) => [name, { version }]),
      ),
      subAgents,
    }
  }

  /**
   * #217 / s-016: post-hoc task outcome for a completed (or any) run.
   * Appends `task.outcome.recorded`; never mutates execution status events.
   * Requires `eventStore`. Last write wins on subsequent `getTaskOutcome`.
   */
  async recordTaskOutcome(input: RecordTaskOutcomeInput): Promise<TaskOutcome> {
    if (!this.eventStore) {
      throw new TaskOutcomeError(
        'recordTaskOutcome requires eventStore (pass eventStore when constructing Milkie)',
      )
    }
    const runId = input?.runId?.trim()
    if (!runId) throw new TaskOutcomeError('recordTaskOutcome requires a non-empty runId')
    const source = input?.source?.trim()
    if (!source) throw new TaskOutcomeError('recordTaskOutcome requires a non-empty source')
    const value = input.value
    if (value !== 'success' && value !== 'failure' && value !== 'partial' && value !== 'unknown') {
      throw new TaskOutcomeError(
        `recordTaskOutcome invalid value "${String(value)}"; expected success|failure|partial|unknown`,
      )
    }

    const events = await this.eventStore.readByRunId(runId)
    if (events.length === 0) {
      throw new TaskOutcomeRunNotFoundError(runId)
    }

    const recordedAt = Date.now()
    const payload: TaskOutcomeRecordedPayload = {
      value,
      source,
      ...(input.note !== undefined ? { note: input.note } : {}),
      ...(input.scores !== undefined ? { scores: input.scores } : {}),
    }
    const event: Event<TaskOutcomeRecordedPayload> = {
      id:        uuid(),
      runId,
      type:      'task.outcome.recorded',
      actor:     'milkie',
      timestamp: recordedAt,
      payload,
    }
    await this.eventStore.append(event)

    return {
      runId,
      value,
      source,
      recordedAt,
      ...(input.note !== undefined ? { note: input.note } : {}),
      ...(input.scores !== undefined ? { scores: input.scores } : {}),
    }
  }

  /**
   * #217 / s-016: latest task outcome for `runId`, or `null` if the run exists
   * but no outcome was recorded. Unknown runId → TaskOutcomeRunNotFoundError.
   */
  /**
   * #246: machine-readable run summary. Does not replace JSONL as source of truth.
   */
  async getRunSummary(runId: string): Promise<RunSummary> {
    if (!this.eventStore) {
      throw new TraceInspectError('getRunSummary requires eventStore')
    }
    const id = runId?.trim()
    if (!id) throw new TraceInspectError('getRunSummary requires a non-empty runId')
    const events = await this.eventStore.readByRunId(id)
    if (events.length === 0) throw new TraceInspectError(`run not found: ${id}`)
    return summarizeRun(events, id)
  }

  async getTaskOutcome(runId: string): Promise<TaskOutcome | null> {
    if (!this.eventStore) {
      throw new TaskOutcomeError(
        'getTaskOutcome requires eventStore (pass eventStore when constructing Milkie)',
      )
    }
    const id = runId?.trim()
    if (!id) throw new TaskOutcomeError('getTaskOutcome requires a non-empty runId')

    const events = await this.eventStore.readByRunId(id)
    if (events.length === 0) {
      throw new TaskOutcomeRunNotFoundError(id)
    }

    let latest: Event<TaskOutcomeRecordedPayload> | undefined
    for (const e of events) {
      if (e.type === 'task.outcome.recorded') {
        latest = e as Event<TaskOutcomeRecordedPayload>
      }
    }
    if (!latest) return null

    const p = latest.payload
    return {
      runId:      id,
      value:      p.value,
      source:     p.source,
      recordedAt: latest.timestamp,
      ...(p.note !== undefined ? { note: p.note } : {}),
      ...(p.scores !== undefined ? { scores: p.scores } : {}),
    }
  }

  /**
   * #227 / s-017: finalize an immutable, evidence-bound task outcome for a run.
   * create-if-absent on the finalization store; never dual-writes into EventStore.
   * Observation API (`recordTaskOutcome` / `getTaskOutcome`) remains independent LWW.
   */
  async finalizeTaskOutcome(input: FinalizeTaskOutcomeInput): Promise<FinalizationAttemptResult> {
    if (!this.eventStore) {
      throw new TaskOutcomeFinalizationConfigurationError(
        'finalizeTaskOutcome requires eventStore (pass eventStore when constructing Milkie)',
      )
    }
    if (!this.outcomeFinalizationStore) {
      throw new TaskOutcomeFinalizationConfigurationError(
        'finalizeTaskOutcome requires outcomeFinalizationStore (pass outcomeFinalizationStore when constructing Milkie)',
      )
    }
    if (!input || typeof input !== 'object') {
      throw new TaskOutcomeFinalizationValidationError('finalizeTaskOutcome input must be an object')
    }
    if (input.expectedState !== 'unfinalized') {
      throw new TaskOutcomeFinalizationValidationError(
        'expectedState must be the literal "unfinalized"',
      )
    }

    const finalizationId = assertFinalizationId(input.finalizationId)
    const { intent, intentHash } = normalizeFinalizationIntent({
      runId: input.runId,
      value: input.value,
      verifierClaim: input.verifierClaim,
      evidence: input.evidence,
      note: input.note,
      scores: input.scores,
    })

    const hasObjectEvidence = intent.evidence.some(e => e.kind === 'object')
    const durable = assertDurabilityCompatibility({
      finalDurability: this.outcomeFinalizationStore.durability,
      eventStore: this.eventStore,
      objectStore: this.traceObjectStore,
      hasObjectEvidence,
    })

    const events = await this.eventStore.readByRunId(intent.runId)
    if (events.length === 0) {
      throw new TaskOutcomeRunNotFoundError(intent.runId)
    }

    // Fast path: already finalized → resolve without re-validating evidence.
    const preexisting = await this.outcomeFinalizationStore.get(intent.runId)
    if (preexisting) {
      return resolveAgainstExisting(preexisting, {
        finalizationId,
        value: intent.value,
        intentHash,
      })
    }

    // New finalization: validate run lifecycle + evidence, then durable-confirm.
    const evidenceCtx = buildEvidenceContext(events)
    await validateEvidenceRefs(intent.evidence, evidenceCtx, this.traceObjectStore)
    await confirmEvidenceDurable({
      runId: intent.runId,
      evidence: intent.evidence,
      crashSafeEvent: durable.crashSafeEvent,
      crashSafeObject: durable.crashSafeObject,
    })

    const finalizedAt = Date.now()
    const withoutHash = buildRecordWithoutHash({
      intent,
      finalizationId,
      intentHash,
      finalizedAt,
    })
    const record = assembleFinalization(withoutHash)

    const createResult = await this.outcomeFinalizationStore.create(record)
    if (createResult.created) {
      return { status: 'finalized', final: createResult.record }
    }
    return resolveAgainstExisting(createResult.existing, {
      finalizationId,
      value: intent.value,
      intentHash,
    })
  }

  /**
   * #227 / s-017: query the immutable final task outcome for a run, or null if
   * the known run is unfinalized. Unknown runId → TaskOutcomeRunNotFoundError.
   * Independent of observation LWW (`getTaskOutcome`).
   */
  async getFinalTaskOutcome(runId: string): Promise<TaskOutcomeFinalization | null> {
    if (!this.eventStore) {
      throw new TaskOutcomeFinalizationConfigurationError(
        'getFinalTaskOutcome requires eventStore (pass eventStore when constructing Milkie)',
      )
    }
    if (!this.outcomeFinalizationStore) {
      throw new TaskOutcomeFinalizationConfigurationError(
        'getFinalTaskOutcome requires outcomeFinalizationStore (pass outcomeFinalizationStore when constructing Milkie)',
      )
    }
    const id = typeof runId === 'string' ? runId.trim() : ''
    if (!id) {
      throw new TaskOutcomeFinalizationValidationError('getFinalTaskOutcome requires a non-empty runId')
    }

    const events = await this.eventStore.readByRunId(id)
    if (events.length === 0) {
      throw new TaskOutcomeRunNotFoundError(id)
    }

    const final = await this.outcomeFinalizationStore.get(id)
    return final ? snapshotFinalization(final) : null
  }

  private parseConfig(data: Record<string, unknown>, systemPrompt: string): AgentConfig {
    const fsm = data['fsm'] as { states: unknown[]; max_tool_calls?: unknown } | undefined
    if (!fsm || !Array.isArray(fsm.states)) {
      throw new Error('Agent config must have fsm.states')
    }

    const maxToolCalls = fsm.max_tool_calls
    if (
      maxToolCalls !== undefined &&
      (typeof maxToolCalls !== 'number' || !Number.isInteger(maxToolCalls) || maxToolCalls < 0)
    ) {
      throw new Error('Agent config fsm.max_tool_calls must be a non-negative integer')
    }

    const parseModelConfig = (m: Record<string, unknown>, label: string) => {
      if (!m || typeof m['provider'] !== 'string' || typeof m['model'] !== 'string' || typeof m['adapter'] !== 'string') {
        throw new Error(`${label} must have provider, model, adapter`)
      }
      const capsRaw = m['capabilities']
      let capabilities: { imageInput?: boolean } | undefined
      if (capsRaw !== undefined) {
        if (!capsRaw || typeof capsRaw !== 'object' || Array.isArray(capsRaw)) {
          throw new Error(`${label}.capabilities must be an object`)
        }
        const img = (capsRaw as Record<string, unknown>)['imageInput']
        if (img !== undefined && typeof img !== 'boolean') {
          throw new Error(`${label}.capabilities.imageInput must be a boolean`)
        }
        capabilities = img === undefined ? {} : { imageInput: img }
      }
      return {
        provider: m['provider'] as string,
        model:    m['model'] as string,
        adapter:  m['adapter'] as string,
        baseUrl:  m['baseUrl'] as string | undefined,
        options:  m['options'] as Record<string, unknown> | undefined,
        ...(capabilities ? { capabilities } : {}),
      }
    }

    const modelRaw = data['model'] as Record<string, unknown> | undefined
    const model = modelRaw ? parseModelConfig(modelRaw, 'Agent config model') : undefined

    // #126: open named model tiers. Each tier is validated like the default model.
    const rawModels = data['models'] as Record<string, Record<string, unknown>> | undefined
    const models = rawModels
      ? Object.fromEntries(Object.entries(rawModels).map(([tier, m]) => {
          return [tier, parseModelConfig(m, `Agent config models.${tier}`)]
        }))
      : undefined

    const agentId =
      (data['agentId'] as string | undefined) ??
      (data['id']      as string | undefined)
    if (!agentId) throw new Error('Agent config must have agentId or id')

    // #235: optional built-in tool allowlist from frontmatter.
    const rawBuiltin = data['builtinTools'] as { allow?: unknown } | undefined
    let builtinTools: { allow: string[] } | undefined
    if (rawBuiltin !== undefined) {
      if (!rawBuiltin || typeof rawBuiltin !== 'object' || !Array.isArray(rawBuiltin.allow)) {
        throw new Error('AgentConfig.builtinTools.allow must be an array of built-in tool names')
      }
      // Full unknown/duplicate validation happens at runtime resolve; keep names here.
      builtinTools = {
        allow: rawBuiltin.allow.map((n, i) => {
          if (typeof n !== 'string' || n.length === 0) {
            throw new Error(`AgentConfig.builtinTools.allow[${i}] must be a non-empty string`)
          }
          return n
        }),
      }
    }

    return {
      agentId,
      version:      (data['version'] as string | undefined) ?? '0.0.0',
      systemPrompt,
      fsm:          fsm as FSMDefinition,
      model,
      models,
      toolboxes:  data['toolboxes']  as Record<string, string> | undefined,
      skills:     data['skills']     as Record<string, string> | undefined,
      skillInstructions: data['skillInstructions'] as Record<string, string> | undefined,
      subAgents:  (data['sub_agents'] ?? data['subAgents']) as Record<string, string> | undefined,
      dispatch:   data['dispatch']   as 'local' | 'queue' | undefined,
      ...(builtinTools ? { builtinTools } : {}),
    }
  }
}

function byProjectionTime(a: ContextProjection, b: ContextProjection): number {
  if (a.deliveredAt !== b.deliveredAt) return a.deliveredAt - b.deliveredAt
  if (a.attachedAt !== b.attachedAt) return a.attachedAt - b.attachedAt
  return a.sourceRunId.localeCompare(b.sourceRunId)
}
