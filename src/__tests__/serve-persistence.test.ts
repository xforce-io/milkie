// #130: serve can run on a persistent backend (SQLite state + Jsonl events) so a
// restarted sidecar recovers a context from its event-sourced checkpoint — no
// alfred-side import/replay. buildServeStores picks the backend; default stays
// in-memory (backward compatible with #86/#124/#126/#128).
import { buildServeStores } from '../cli/serve'
import { Milkie } from '../runtime/Milkie'
import { BroadcastingEventStore } from '../trace/BroadcastingEventStore'
import { MemoryStore } from '../store/MemoryStore'
import { MemoryEventStore } from '../trace/MemoryEventStore'
import { isCrashSafeEventStore } from '../trace/EventStore'
import type { Event } from '../trace/types'
import type { IModelGateway, ModelRequest, ModelResponse } from '../types/model'
import type { AgentConfig } from '../types/agent'
import type { ToolDefinition } from '../types/tool'
import fs from 'fs'
import path from 'path'
import os from 'os'

const recorderAgent: AgentConfig = {
  agentId: 'recorder', version: '1.0.0', systemPrompt: 'answer',
  fsm: { states: [{ name: 'react', type: 'llm', max_iterations: 50 }] },
  model: { provider: 'test', model: 'test', adapter: 'test' },
}

function factWriter(): ToolDefinition {
  return {
    name: 'record_fact', description: 'record a fact',
    inputSchema: { type: 'object', properties: { key: { type: 'string' }, value: { type: 'string' } }, required: ['key', 'value'] },
    handler: async (input: unknown, ctx) => {
      const { key, value } = input as { key: string; value: string }
      ctx.workingMemory.set(key, value)
      return { recorded: key }
    },
  }
}

/** Each turn: first call records fact{n} (tool_use), second call completes. */
function multiTurnRecorder(): IModelGateway {
  let calls = 0, facts = 0
  return {
    async complete(_req: ModelRequest): Promise<ModelResponse> {
      calls++
      if (calls % 2 === 1) {
        facts++
        const input = { key: `fact${facts}`, value: `v${facts}` }
        return { content: [{ type: 'tool_use', id: `c${facts}`, name: 'record_fact', input }], toolCalls: [{ id: `c${facts}`, name: 'record_fact', input }], finishReason: 'tool_use' }
      }
      return { content: [{ type: 'text', text: 'done' }], toolCalls: [], finishReason: 'end_turn' }
    },
    async *stream(_r: ModelRequest): AsyncIterable<never> { yield* [] },
  }
}

function closeIfPossible(store: unknown): void {
  if (store && typeof (store as { close?: unknown }).close === 'function') (store as { close(): void }).close()
}

let tmpDir: string
beforeEach(() => { tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'milkie-persist-')) })
afterEach(() => { fs.rmSync(tmpDir, { recursive: true, force: true }) })

describe('#130 buildServeStores — backend selection', () => {
  it('defaults to in-memory stores (no data-dir, no files written)', async () => {
    const { stateStore } = await buildServeStores({})
    expect(stateStore).toBeInstanceOf(MemoryStore)
    await stateStore.set('k', 'v')
    expect(await stateStore.get('k')).toBe('v')
  })

  it('state-store=sqlite persists state to disk across fresh store instances (restart)', async () => {
    const first = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    await first.stateStore.set('context:C:checkpoint-run:latest', 'run-1')
    closeIfPossible(first.stateStore)
    expect(fs.existsSync(path.join(tmpDir, 'state.sqlite'))).toBe(true)

    // A brand-new store instance over the same data-dir reads the persisted value.
    const second = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    expect(await second.stateStore.get('context:C:checkpoint-run:latest')).toBe('run-1')
    closeIfPossible(second.stateStore)
  })

  it('state-store=sqlite persists events to disk (one jsonl file per run)', async () => {
    const { stateStore, eventStore } = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    await eventStore.append({ id: 'e1', runId: 'run-1', type: 'agent.run.started', actor: 'a', timestamp: 1, payload: { agentId: 'a', goal: 'g', input: 'hi', contextId: 'C' } })
    closeIfPossible(stateStore)

    const re = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    const events = await re.eventStore.readByRunId('run-1')
    expect(events[0]).toMatchObject({ runId: 'run-1', type: 'agent.run.started' })
    expect(events).toHaveLength(1)
    closeIfPossible(re.stateStore)
  })

  it('only reconciles legacy abandoned runs during explicit offline migration', async () => {
    const runsDir = path.join(tmpDir, 'runs')
    fs.mkdirSync(runsDir, { recursive: true })
    const started: Event = {
      id: 'started', runId: 'run-abandoned', type: 'agent.run.started', actor: 'runtime', timestamp: 1,
      payload: { agentId: 'recorder', goal: 'g', input: 'hi', contextId: 'C' },
    }
    fs.writeFileSync(path.join(runsDir, 'run-abandoned.jsonl'), `${JSON.stringify(started)}\n`)
    const completed: Event = {
      id: 'completed', runId: 'run-complete', type: 'agent.run.completed', actor: 'runtime', timestamp: 2,
      payload: { status: 'completed', lastTextOutput: 'ok' },
    }
    fs.writeFileSync(
      path.join(runsDir, 'run-complete.jsonl'),
      `${JSON.stringify({ ...started, runId: 'run-complete' })}\n${JSON.stringify(completed)}\n`,
    )

    const first = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    expect(await first.eventStore.readByRunId('run-abandoned')).toHaveLength(1)
    expect(await new Milkie(first).migrateSessions({ confirmedStopped: true })).toEqual({ migrated: true })
    const firstEvents = await first.eventStore.readByRunId('run-abandoned')
    expect(firstEvents.filter(event => event.type === 'agent.run.completed')).toHaveLength(1)
    expect(firstEvents.at(-1)?.payload).toMatchObject({
      status: 'interrupted',
      error: {
        code: 'RUN_ABANDONED', phase: 'recovery', retryable: true,
      },
    })
    expect(await first.eventStore.readByRunId('run-complete')).toHaveLength(2)
    closeIfPossible(first.stateStore)

    const second = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    expect(await new Milkie(second).migrateSessions({ confirmedStopped: true })).toEqual({ migrated: false })
    const secondEvents = await second.eventStore.readByRunId('run-abandoned')
    expect(secondEvents.filter(event => event.type === 'agent.run.completed')).toHaveLength(1)
    closeIfPossible(second.stateStore)
  })

  it('state-store=sqlite without data-dir is rejected', async () => {
    await expect(buildServeStores({ stateStore: 'sqlite' })).rejects.toThrow(/data-dir/)
  })

  it('keeps a published SQLite checkpoint and reuses an already-written terminal when its confirmation failed', async () => {
    const { stateStore, eventStore } = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    if (!isCrashSafeEventStore(eventStore)) throw Error('Test requires durable events')
    const confirm = eventStore.confirmRunDurable.bind(eventStore)
    let failConfirmation = true
    jest.spyOn(eventStore, 'confirmRunDurable').mockImplementation(async runId => {
      await confirm(runId)
      if (failConfirmation && (await eventStore.readByRunId(runId)).some(e => e.type === 'agent.run.completed')) {
        failConfirmation = false
        throw Error('lost terminal acknowledgment')
      }
    })
    const milkie = new Milkie({ stateStore, eventStore, gateway: multiTurnRecorder(), tools: [factWriter()] })
    milkie.registerAgent(recorderAgent)
    const request = { contextId: 'terminal-ack', agentId: 'recorder', goal: 'go', input: 'remember' }
    try {
      await expect(milkie.invoke(request)).rejects.toMatchObject({ code: 'SESSION_STATE_UNKNOWN' })
      const blocked = await milkie.getContextState(request.contextId)
      const { runId, operationId } = blocked.activeOperation!
      expect(blocked.latestCheckpoint).toMatchObject({ runId })
      await expect(milkie.invoke(request)).rejects.toMatchObject({ code: 'CONTEXT_BUSY' })
      const reconcile = { contextId: request.contextId, operationId, actor: 'fixture', reason: 'invoke and local handlers settled', confirmedStopped: true }
      expect(await milkie.reconcileSession(reconcile)).toMatchObject({ status: 'released', audit: { terminal: 'existing' } })
      expect((await eventStore.readByRunId(runId!)).filter(e => e.type === 'agent.run.completed')).toEqual([
        expect.objectContaining({ payload: expect.objectContaining({ status: 'completed' }) }),
      ])
      expect((await milkie.getContextState(request.contextId)).latestCheckpoint).toEqual(blocked.latestCheckpoint)
    } finally { closeIfPossible(stateStore) }
  })

  it('requires real state atomicity and an explicit offline check for a legacy event backend', async () => {
    const state = new MemoryStore()
    const legacyState = {
      get: state.get.bind(state), set: state.set.bind(state), delete: state.delete.bind(state),
      exists: state.exists.bind(state), list: state.list.bind(state), compareAndSet: state.compareAndSet.bind(state),
    }
    const gateway = multiTurnRecorder()
    const model = jest.spyOn(gateway, 'complete')
    const legacy = new Milkie({ stateStore: legacyState, gateway })
    legacy.registerAgent(recorderAgent)
    const request = { contextId: 'legacy', agentId: 'recorder', goal: 'go', input: 'test' }
    await expect(legacy.invoke(request)).rejects.toMatchObject({ code: 'SESSION_STORE_UNSUPPORTED' })
    expect(model).not.toHaveBeenCalled()

    const events = new MemoryEventStore()
    const eventStore = {
      append: events.append.bind(events), readByRunId: events.readByRunId.bind(events), readRange: events.readRange.bind(events),
    }
    const migrated = new Milkie({ stateStore: state, eventStore, gateway, tools: [factWriter()] })
    migrated.registerAgent(recorderAgent)
    await expect(migrated.invoke(request)).rejects.toMatchObject({ code: 'SESSION_MIGRATION_REQUIRED' })
    await expect(migrated.migrateSessions({ confirmedStopped: true })).rejects.toMatchObject({ code: 'SESSION_MIGRATION_REQUIRED' })
    await expect(migrated.invoke(request)).rejects.toMatchObject({ code: 'SESSION_MIGRATION_REQUIRED' })
    expect(model).not.toHaveBeenCalled()
    await expect(migrated.migrateSessions({ confirmedStopped: true, opaqueTraceVerified: true })).resolves.toEqual({ migrated: true })
    expect((await migrated.invoke(request)).status).toBe('completed')
    const bundle = await migrated.exportSession(request.contextId)
    await expect(migrated.importSession(bundle)).rejects.toMatchObject({ code: 'SESSION_EVENT_STORE_UNSUPPORTED' })
  })

  it('an unknown backend fails fast instead of silently falling back to memory', async () => {
    // A typo (or an unsupported backend like redis) must NOT silently run in-memory:
    // the user would think persistence is on and lose sessions on restart.
    await expect(buildServeStores({ stateStore: 'sqltie' as 'sqlite', dataDir: tmpDir })).rejects.toThrow(/sqltie|state-store|backend/)
    await expect(buildServeStores({ stateStore: 'redis' as 'sqlite', dataDir: tmpDir })).rejects.toThrow(/redis|state-store|backend/)
  })

  it('explicit memory and omitted both resolve to in-memory (the only non-throwing non-sqlite values)', async () => {
    expect((await buildServeStores({ stateStore: 'memory' })).stateStore).toBeInstanceOf(MemoryStore)
    expect((await buildServeStores({})).stateStore).toBeInstanceOf(MemoryStore)
  })
})

describe('#130 restart recovery — same contextId continues from checkpoint after a fresh instance', () => {
  it('a new Milkie over the same data-dir sees the prior turns\' context', async () => {
    const contextId = 'C'

    // Instance 1: persistent stores, two turns that record facts into working memory.
    const s1 = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    const m1 = new Milkie({ stateStore: s1.stateStore, eventStore: s1.eventStore, gateway: multiTurnRecorder(), tools: [factWriter()] })
    m1.registerAgent(recorderAgent)
    await m1.invoke({ agentId: 'recorder', goal: 'g', input: 'turn1', contextId })  // → fact1
    await m1.invoke({ agentId: 'recorder', goal: 'g', input: 'turn2', contextId })  // → fact2
    closeIfPossible(s1.stateStore)   // simulate shutdown: release the SQLite handle

    // Instance 2: brand-new stores over the SAME data-dir (a "restart"). A capturing
    // gateway records the prompt the recovered turn assembles.
    let captured: ModelRequest | undefined
    const capturing: IModelGateway = {
      async complete(req: ModelRequest): Promise<ModelResponse> {
        captured ??= req
        return { content: [{ type: 'text', text: 'ok' }], toolCalls: [], finishReason: 'end_turn' }
      },
      async *stream(_r: ModelRequest): AsyncIterable<never> { yield* [] },
    }
    const s2 = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    const m2 = new Milkie({ stateStore: s2.stateStore, eventStore: s2.eventStore, gateway: capturing, tools: [factWriter()] })
    m2.registerAgent(recorderAgent)
    await m2.invoke({ agentId: 'recorder', goal: 'g', input: 'turn3', contextId })
    closeIfPossible(s2.stateStore)

    // The recovered turn's prompt carries the prior turns' working memory — restored
    // from the on-disk checkpoint event + pointer, no import/replay.
    const prompt = JSON.stringify(captured)
    expect(prompt).toContain('fact1')
    expect(prompt).toContain('fact2')
  })

  // The serve scenario: after a restart, /resume reuses the runId but emits no
  // fresh agent.run.started, so a new BroadcastingEventStore must still fan the
  // resumed run's trace/progress events out to the contextId SSE subscriber.
  it('a fresh BroadcastingEventStore still delivers the resumed run\'s tool/trace events after restart', async () => {
    const contextId = 'C'

    // Instance 1 (persistent): one turn to completion → checkpoint + persisted started.
    const s1 = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    const b1 = new BroadcastingEventStore(s1.eventStore)
    const m1 = new Milkie({ stateStore: s1.stateStore, eventStore: b1, gateway: multiTurnRecorder(), tools: [factWriter()] })
    m1.registerAgent(recorderAgent)
    await m1.invoke({ agentId: 'recorder', goal: 'g', input: 'turn1', contextId })
    closeIfPossible(s1.stateStore)

    // Instance 2 (restart): brand-new stores AND a brand-new broadcaster (empty map).
    const s2 = await buildServeStores({ stateStore: 'sqlite', dataDir: tmpDir })
    const b2 = new BroadcastingEventStore(s2.eventStore)
    const m2 = new Milkie({ stateStore: s2.stateStore, eventStore: b2, gateway: multiTurnRecorder(), tools: [factWriter()] })
    m2.registerAgent(recorderAgent)

    const seen: Event[] = []
    const unsub = b2.subscribe(contextId, e => { seen.push(e) })
    await m2.resume(`context:${contextId}:checkpoint:latest`, 'recorder', 'continue', 'continue')
    unsub()
    closeIfPossible(s2.stateStore)

    // The resumed run's tool chain reached the subscriber (would be empty before the
    // back-fill fix — the new broadcaster never saw this runId's started event live).
    expect(seen.some(e => e.type === 'tool.responded')).toBe(true)
    expect(seen.length).toBeGreaterThan(0)
  })

  it('default (memory) does NOT recover across instances — confirms persistence is what enables recovery', async () => {
    const contextId = 'C'
    const s1 = await buildServeStores({})
    const m1 = new Milkie({ stateStore: s1.stateStore, eventStore: s1.eventStore, gateway: multiTurnRecorder(), tools: [factWriter()] })
    m1.registerAgent(recorderAgent)
    await m1.invoke({ agentId: 'recorder', goal: 'g', input: 'turn1', contextId })

    let captured: ModelRequest | undefined
    const capturing: IModelGateway = {
      async complete(req: ModelRequest): Promise<ModelResponse> { captured ??= req; return { content: [{ type: 'text', text: 'ok' }], toolCalls: [], finishReason: 'end_turn' } },
      async *stream(_r: ModelRequest): AsyncIterable<never> { yield* [] },
    }
    const s2 = await buildServeStores({})   // fresh in-memory stores: nothing carried over
    const m2 = new Milkie({ stateStore: s2.stateStore, eventStore: s2.eventStore, gateway: capturing, tools: [factWriter()] })
    m2.registerAgent(recorderAgent)
    await m2.invoke({ agentId: 'recorder', goal: 'g', input: 'turn2', contextId })

    expect(JSON.stringify(captured)).not.toContain('fact1')
  })
})
