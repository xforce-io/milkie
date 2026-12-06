import { randomUUID } from 'node:crypto'
import { hostname } from 'node:os'
import type { IAtomicSessionStore, IStateStore } from '../types/store.js'

export type CheckpointReference =
  | { runId: string; checkpointId: string }
  | { runId: string; eventId: string }
  | { runId: string; legacyKey: string }

export interface SessionOperationTarget {
  contextId: string
  operationId: string
}

export interface SessionOperation extends SessionOperationTarget {
  kind: 'run' | 'import'
  runId?: string
  reusableRunId?: boolean
  owner: { host: string; pid: number; instanceId: string }
  startedAt: number
  heartbeatAt: number
  interruptRequested?: true
  phase: 'active' | 'unknown' | 'reconciling'
  startedEventId?: string
  terminalEventId?: string
  parent?: SessionOperationTarget
}

interface SessionRecord {
  revision: number
  mutationId: string
  latest?: CheckpointReference
  operation?: SessionOperation
}

export interface RecoveryAudit extends SessionOperationTarget {
  runId?: string
  actor: string
  reason: string
  requestedAt: number
  completedAt?: number
  terminal?: 'existing' | 'abandoned' | 'not_recorded'
}

type Writes = Parameters<IAtomicSessionStore['commitSession']>[1]
type Checks = Parameters<IAtomicSessionStore['commitSession']>[0]
type Mutation<T> = { result: T; next?: Omit<SessionRecord, 'revision' | 'mutationId'>; writes?: Writes; checks?: Checks }

const OWNER = { host: hostname(), pid: process.pid, instanceId: randomUUID() }
const DOMAIN_KEY = 'milkie:session:version'
const CURRENT = 1
const PREPARING = 'preparing:1'
const UNKNOWN_AFTER_MS = 30_000

const sessionKey = (contextId: string) => `milkie:session:context:${contextId}`
const auditKey = (operationId: string) => `milkie:session:audit:${operationId}`

export function sessionError(code: string, message: string): Error & { code: string } {
  return Object.assign(new Error(message), { code })
}

export class SessionImportConflictError extends Error {
  readonly code = 'SESSION_IMPORT_CONFLICT'

  constructor(contextId: string, expectedLatestRunId: string) {
    super(`Session ${contextId} advanced after export; expected latest run ${expectedLatestRunId}`)
    this.name = 'SessionImportConflictError'
  }
}

/** State-side authority. This class has no process-local ownership table;
 * all mutation results come from the atomic back end or a read-back. */
export class SessionCoordinator {
  constructor(
    private readonly store: IStateStore,
    private readonly hasLegacyTrace: () => Promise<boolean>,
  ) {}

  private atomic(): IAtomicSessionStore {
    const store = this.store as Partial<IAtomicSessionStore>
    if (typeof store.commitSession !== 'function') {
      throw sessionError('SESSION_STORE_UNSUPPORTED', 'State store does not implement atomic session commits')
    }
    return this.store as IAtomicSessionStore
  }

  async isReady(): Promise<boolean> {
    return await this.store.get(DOMAIN_KEY) === CURRENT
  }

  async read(contextId: string): Promise<SessionRecord | undefined> {
    return structuredClone(await this.store.get(sessionKey(contextId))) as SessionRecord | undefined
  }

  active(record: SessionRecord | undefined): SessionOperation | undefined {
    const op = record?.operation
    if (op?.phase === 'active' && Date.now() - op.heartbeatAt >= UNKNOWN_AFTER_MS) return { ...op, phase: 'unknown' }
    return op
  }

  async legacyKeys(): Promise<Array<{ key: string; value: unknown }>> {
    return (await this.store.list('context:')).filter(({ key }) =>
      /^context:.+:(?:checkpoint-run:latest|checkpoint:latest|interrupt)$/.test(key))
  }

  private async prepareEmptyDomain(): Promise<void> {
    this.atomic()
    const version = await this.store.get(DOMAIN_KEY)
    if (version === CURRENT) return
    if (version !== undefined || (await this.legacyKeys()).length || await this.hasLegacyTrace()) {
      // Re-read: another writer may have initialized this previously empty domain.
      if (await this.isReady()) return
      throw sessionError('SESSION_MIGRATION_REQUIRED', 'Stop legacy writers and migrate this session data domain before use')
    }
    await this.setVersion(undefined, CURRENT)
    if (!await this.isReady()) throw sessionError('SESSION_MIGRATION_REQUIRED', 'Session data domain is not ready')
  }

  private async setVersion(expected: unknown, next: typeof CURRENT | typeof PREPARING): Promise<void> {
    const store = this.atomic()
    try {
      await store.commitSession([{ key: DOMAIN_KEY, expected }], [{ key: DOMAIN_KEY, value: next }])
    } catch (cause) {
      if (await this.store.get(DOMAIN_KEY).catch(() => undefined) !== next) {
        throw Object.assign(sessionError('SESSION_STATE_UNKNOWN', 'Could not confirm the session data domain version'), { cause })
      }
    }
  }

  async beginMigration(): Promise<boolean> {
    if (await this.isReady()) return false
    await this.setVersion(undefined, PREPARING)
    const version = await this.store.get(DOMAIN_KEY)
    if (version === CURRENT) return false
    if (version !== PREPARING) throw sessionError('SESSION_MIGRATION_REQUIRED', 'Unrecognized session data domain version')
    return true
  }

  async migrateReference(contextId: string, latest: CheckpointReference): Promise<void> {
    const key = sessionKey(contextId)
    const next: SessionRecord = { revision: 1, mutationId: randomUUID(), latest }
    await this.atomic().commitSession([{ key: DOMAIN_KEY, expected: PREPARING }, { key, expected: undefined }], [{ key, value: next }])
    const stored = await this.read(contextId)
    if (JSON.stringify(stored?.latest) !== JSON.stringify(latest)) {
      throw sessionError('SESSION_STATE_UNKNOWN', `Cannot confirm migrated checkpoint for session ${contextId}`)
    }
  }

  async finishMigration(): Promise<void> {
    await this.setVersion(PREPARING, CURRENT)
    if (!await this.isReady()) throw sessionError('SESSION_STATE_UNKNOWN', 'Could not confirm session migration')
  }

  async acquire(
    contextId: string,
    options: Pick<SessionOperation, 'kind' | 'runId' | 'parent' | 'reusableRunId'> & { expectedLatestRunId?: string; traced?: boolean },
  ): Promise<{ operation: SessionOperation; latest?: CheckpointReference }> {
    await this.prepareEmptyDomain()
    const now = Date.now()
    const operation: SessionOperation = {
      contextId, operationId: randomUUID(), kind: options.kind, runId: options.runId,
      owner: { ...OWNER }, phase: 'active', startedAt: now, heartbeatAt: now,
      ...(options.reusableRunId ? { reusableRunId: true } : {}),
      ...(options.parent ? { parent: { contextId: options.parent.contextId, operationId: options.parent.operationId } } : {}),
      ...(options.traced ? { startedEventId: randomUUID(), terminalEventId: randomUUID() } : {}),
    }
    return this.update(contextId, async current => {
      if (current?.operation) {
        throw Object.assign(sessionError('CONTEXT_BUSY', `Session ${contextId} already has an active operation`), {
          activeOperation: this.active(current),
        })
      }
      const latest = current?.latest
      if (options.expectedLatestRunId !== undefined && options.expectedLatestRunId !== latest?.runId) {
        throw new SessionImportConflictError(contextId, options.expectedLatestRunId)
      }
      const checks: Array<Checks[number]> = []
      // Check all ancestors in the same transaction that registers the child.
      // Interrupt then either precedes registration (blocked) or follows it
      // (observed via the saved ancestry by the child).
      for (let parent = operation.parent; parent;) {
        const record = await this.read(parent.contextId)
        if (record?.operation?.operationId !== parent.operationId || record.operation.phase !== 'active' || record.operation.interruptRequested) {
          throw sessionError('RUN_INTERRUPTED', 'Parent operation is no longer accepting child execution')
        }
        checks.push({ key: sessionKey(parent.contextId), expected: record })
        parent = record.operation.parent
      }
      return { next: { latest, operation }, result: { operation, latest }, checks }
    })
  }

  async requestInterrupt(contextId: string, target?: { runId: string; operationId?: string }): Promise<'signaled' | 'no_active_run'> {
    let selected = target?.operationId
    return this.update<'signaled' | 'no_active_run'>(contextId, current => {
      const op = current?.operation
      if (op?.kind !== 'run' || op.phase === 'reconciling' || (target && target.runId !== op.runId)) return { result: 'no_active_run' }
      if (selected && selected !== op.operationId) return { result: 'no_active_run' }
      if (target && op.reusableRunId && !target.operationId) {
        throw sessionError('INTERRUPT_TARGET_INCOMPLETE', 'A reusable run ID requires an exact operation ID')
      }
      selected = op.operationId
      if (op.interruptRequested) return { result: 'signaled' }
      return { next: { latest: current?.latest, operation: { ...op, interruptRequested: true } }, result: 'signaled' }
    })
  }

  async shouldInterrupt(target: SessionOperationTarget): Promise<boolean> {
    for (let t: SessionOperationTarget | undefined = target; t;) {
      const op: SessionOperation | undefined = (await this.read(t.contextId))?.operation
      if (!op || op.operationId !== t.operationId || op.phase !== 'active' || op.interruptRequested) return true
      t = op.parent
    }
    return false
  }

  async heartbeat(target: SessionOperationTarget): Promise<boolean> {
    return this.update(target.contextId, current => {
      const op = this.owned(current, target)
      if (!op || op.phase !== 'active') return { result: false }
      return { next: { latest: current?.latest, operation: { ...op, heartbeatAt: Date.now() } }, result: true }
    })
  }

  async markUnknown(target: SessionOperationTarget): Promise<void> {
    await this.update(target.contextId, current => {
      const op = this.owned(current, target)
      if (!op || op.phase !== 'active') return { result: undefined }
      return { next: { latest: current?.latest, operation: { ...op, phase: 'unknown' } }, result: undefined }
    })
  }

  async publish(target: SessionOperationTarget, expected: CheckpointReference | undefined, latest: CheckpointReference, variables?: Writes): Promise<boolean> {
    return this.update(target.contextId, current => {
      const op = this.owned(current, target)
      if (op?.phase !== 'active' || JSON.stringify(current?.latest) !== JSON.stringify(expected)) return { result: false }
      return { next: { latest, operation: op }, writes: variables, result: true }
    })
  }

  async release(target: SessionOperationTarget): Promise<boolean> {
    return this.update(target.contextId, current => {
      const op = this.owned(current, target)
      if (!op || op.phase === 'reconciling') return { result: false }
      return { next: { latest: current?.latest }, result: true }
    })
  }

  async getRecoveryAudit(target: SessionOperationTarget): Promise<RecoveryAudit | undefined> {
    const audit = await this.store.get(auditKey(target.operationId)) as RecoveryAudit | undefined
    return audit?.contextId === target.contextId ? structuredClone(audit) : undefined
  }

  async beginRecovery(target: SessionOperationTarget, actor: string, reason: string): Promise<{ audit: RecoveryAudit; operation?: SessionOperation } | null> {
    return this.update<{ audit: RecoveryAudit; operation?: SessionOperation } | null>(target.contextId, async current => {
      const audit = await this.getRecoveryAudit(target)
      if (audit?.completedAt !== undefined) return { result: { audit } }
      const op = this.owned(current, target)
      if (!op) return { result: null }
      if (audit) return { result: { audit, operation: op } }
      const prepared: RecoveryAudit = {
        contextId: target.contextId, operationId: target.operationId, runId: op.runId, actor, reason, requestedAt: Date.now(),
      }
      const operation: SessionOperation = { ...op, phase: 'reconciling' }
      return {
        next: { latest: current?.latest, operation },
        writes: [{ key: auditKey(target.operationId), value: prepared }], result: { audit: prepared, operation },
      }
    })
  }

  async completeRecovery(target: SessionOperationTarget, terminal: NonNullable<RecoveryAudit['terminal']>): Promise<'released' | 'already_released' | 'operation_mismatch'> {
    return this.update<'released' | 'already_released' | 'operation_mismatch'>(target.contextId, async current => {
      const op = this.owned(current, target)
      const audit = await this.getRecoveryAudit(target)
      if (audit?.completedAt !== undefined) return { result: 'already_released' }
      if (!audit || op?.phase !== 'reconciling') return { result: 'operation_mismatch' }
      return {
        next: { latest: current?.latest },
        writes: [{ key: auditKey(target.operationId), value: { ...audit, completedAt: Date.now(), terminal } }],
        result: 'released',
      }
    })
  }

  private owned(record: SessionRecord | undefined, target: SessionOperationTarget): SessionOperation | undefined {
    const op = record?.operation
    return op?.operationId === target.operationId ? op : undefined
  }

  private async update<T>(contextId: string, plan: (current: SessionRecord | undefined) => Mutation<T> | Promise<Mutation<T>>): Promise<T> {
    const store = this.atomic()
    const key = sessionKey(contextId)
    for (;;) {
      const current = await this.read(contextId)
      const { next, result, writes = [], checks = [] } = await plan(current)
      if (!next) return result
      const updated: SessionRecord = { ...next, revision: (current?.revision ?? 0) + 1, mutationId: randomUUID() }
      try {
        if (await store.commitSession(
          [{ key: DOMAIN_KEY, expected: CURRENT }, { key, expected: current }, ...checks],
          [{ key, value: updated }, ...writes],
        )) return result
      } catch (cause) {
        if ((await this.read(contextId).catch(() => undefined))?.mutationId === updated.mutationId) return result
        throw Object.assign(sessionError('SESSION_STATE_UNKNOWN', `Could not confirm the update of session ${contextId}`), { cause })
      }
      if (!await this.isReady()) throw sessionError('SESSION_MIGRATION_REQUIRED', 'Session data domain is not ready')
    }
  }
}
