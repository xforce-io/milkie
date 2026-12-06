import { MemoryStore } from '../store/MemoryStore'
import { SessionCoordinator } from '../runtime/SessionCoordinator'
import type { IAtomicSessionStore } from '../types/store'

describe('SessionCoordinator', () => {
  it('rejects stale owners even when the caller reuses the same run ID', async () => {
    const store = new MemoryStore()
    const a = new SessionCoordinator(store, async () => false)
    const b = new SessionCoordinator(store, async () => false)
    const run = { kind: 'run', runId: 'reused', reusableRunId: true } as const
    const first = await a.acquire('ctx', run)
    await expect(b.acquire('ctx', { kind: 'import', expectedLatestRunId: 'stale' })).rejects.toMatchObject({ code: 'CONTEXT_BUSY' })
    const point = { runId: 'reused', checkpointId: 'published' }
    expect(await a.publish(first.operation, first.latest, point)).toBe(true)
    expect(await a.release(first.operation)).toBe(true)
    await expect(b.acquire('ctx', { kind: 'import', expectedLatestRunId: 'stale' })).rejects.toMatchObject({ code: 'SESSION_IMPORT_CONFLICT' })
    const second = await b.acquire('ctx', run)
    expect(second.latest).toEqual(point)
    expect(second.operation.operationId).not.toEqual(first.operation.operationId)
    const projection = b.active(await b.read('ctx'))!
    projection.operationId = first.operation.operationId
    expect(b.active(await b.read('ctx'))?.operationId).toBe(second.operation.operationId)
    expect(await a.release(first.operation)).toBe(false)
    expect(await a.publish(first.operation, point, { ...point, checkpointId: 'late' })).toBe(false)
    await expect(a.requestInterrupt('ctx', { runId: run.runId })).rejects.toMatchObject({ code: 'INTERRUPT_TARGET_INCOMPLETE' })
    expect(await a.requestInterrupt('ctx', { runId: run.runId, operationId: first.operation.operationId })).toBe('no_active_run')
    expect(await b.shouldInterrupt(second.operation)).toBe(false)
    expect(await a.requestInterrupt('ctx', { runId: run.runId, operationId: second.operation.operationId })).toBe('signaled')
    expect(await b.shouldInterrupt(second.operation)).toBe(true)
  })

  it('blocks a blob-only domain until migration completes and preserves the old key', async () => {
    const store = new MemoryStore()
    const session = new SessionCoordinator(store, async () => false)
    const legacyKey = 'context:old:checkpoint:latest'
    const blob = { marker: 'prior state' }
    await store.set(legacyKey, blob)
    const run = { kind: 'run', runId: 'new' } as const
    await expect(session.acquire('new', run)).rejects.toMatchObject({ code: 'SESSION_MIGRATION_REQUIRED' })
    expect(await session.beginMigration()).toBe(true)
    const point = { runId: 'prior', legacyKey }
    await session.migrateReference('old', point)
    await expect(session.acquire('old', run)).rejects.toMatchObject({ code: 'SESSION_MIGRATION_REQUIRED' })
    expect(await session.beginMigration()).toBe(true)
    await session.migrateReference('old', point)
    await session.finishMigration()
    expect((await session.acquire('old', run)).latest).toEqual(point)
    expect(await store.get(legacyKey)).toEqual(blob)
  })

  it('never retargets a context interrupt whose compare lost to a replacement run', async () => {
    const store = new MemoryStore()
    const session = new SessionCoordinator(store, async () => false)
    const first = await session.acquire('ctx', { kind: 'run', runId: 'first' })
    let continueCommit!: () => void
    let notifyCommit!: () => void
    const startedCommit = new Promise<void>(resolve => { notifyCommit = resolve })
    const resumeCommit = new Promise<void>(resolve => { continueCommit = resolve })
    const commit = store.commitSession.bind(store)
    jest.spyOn(store, 'commitSession').mockImplementationOnce(async (...args: Parameters<IAtomicSessionStore['commitSession']>) => {
      notifyCommit()
      await resumeCommit
      return commit(...args)
    })
    const interrupt = session.requestInterrupt('ctx')
    await startedCommit
    expect(await session.release(first.operation)).toBe(true)
    const second = await session.acquire('ctx', { kind: 'run', runId: 'second' })
    continueCommit()
    expect(await interrupt).toBe('no_active_run')
    expect(await session.shouldInterrupt(second.operation)).toBe(false)
  })

  it('records only the recovery evidence and cannot replay a release against the next run', async () => {
    const session = new SessionCoordinator(new MemoryStore(), async () => false)
    const { operation } = await session.acquire('ctx', { kind: 'run', runId: 'old' })
    const prepared = await session.beginRecovery(operation, 'operator', 'test process stopped')
    expect(prepared?.audit).toEqual({
      contextId: 'ctx', operationId: operation.operationId, runId: 'old',
      actor: 'operator', reason: 'test process stopped', requestedAt: expect.any(Number),
    })
    expect((await Promise.all([
      session.completeRecovery(operation, 'not_recorded'),
      session.completeRecovery(operation, 'not_recorded'),
    ])).sort()).toEqual(['already_released', 'released'])
    const next = await session.acquire('ctx', { kind: 'run', runId: 'new' })
    expect(await session.beginRecovery(operation, 'other', 'retry')).toEqual({
      audit: { ...prepared?.audit, terminal: 'not_recorded', completedAt: expect.any(Number) },
    })
    expect(await session.completeRecovery(operation, 'not_recorded')).toBe('already_released')
    expect((await session.read('ctx'))?.operation).toEqual(next.operation)
  })
})
