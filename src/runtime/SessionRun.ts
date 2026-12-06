import type { IStateStore } from '../types/store.js'
import type { IEventStore } from '../trace/EventStore.js'
import { SessionCoordinator, sessionError, type CheckpointReference, type SessionOperation } from './SessionCoordinator.js'

/** Only the native runtime may supply an admitted run or isolated replay. */
export const nativeSession = Symbol('nativeSession')

export function sessionCoordinator(store: IStateStore, events?: IEventStore | null): SessionCoordinator {
  // An opaque event backend needs the host to explicitly initialize/migrate
  // the state domain; a missing enumeration is not proof that it is empty.
  return new SessionCoordinator(store, async () => events ? !events.listRunIds || (await events.listRunIds()).length > 0 : false)
}

/** Local lifetime of one admitted run. Durable ownership is checked separately. */
export class SessionRun {
  private accepting = true
  private uncertain = false
  private readonly effects = new Set<Promise<unknown>>()
  private readonly heartbeat: ReturnType<typeof setInterval>
  interrupted = false

  constructor(
    readonly coordinator: SessionCoordinator,
    readonly operation: SessionOperation,
    public latest?: CheckpointReference,
  ) {
    const lost = () => { if (this.accepting) this.retain() }
    this.heartbeat = setInterval(() => {
      void coordinator.heartbeat(operation).then(ok => { if (!ok) lost() }, lost)
    }, 10_000)
    this.heartbeat.unref()
  }

  get eventIds(): { startedEventId: string; terminalEventId: string } | undefined {
    const { startedEventId, terminalEventId } = this.operation
    return startedEventId && terminalEventId ? { startedEventId, terminalEventId } : undefined
  }

  async checkInterrupted(): Promise<boolean> {
    if (this.uncertain) throw sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm run ownership')
    try {
      return this.interrupted || await this.coordinator.shouldInterrupt(this.operation)
    } catch (cause) {
      this.retain()
      throw Object.assign(sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm run ownership'), { cause })
    }
  }

  async effect<T>(execute: () => T | Promise<T>): Promise<T> {
    // Check again after the async ownership read: the I/O wrapper may have
    // returned and closed this scope before a delayed callback gets here.
    if (!this.accepting || await this.checkInterrupted() || !this.accepting || this.interrupted) {
      throw sessionError('RUN_INTERRUPTED', 'Run is no longer accepting effects')
    }
    const pending = Promise.resolve().then(() => {
      if (!this.accepting || this.interrupted) throw sessionError('RUN_INTERRUPTED', 'Run is no longer accepting effects')
      return execute()
    })
    this.effects.add(pending)
    try { return await pending } finally { this.effects.delete(pending) }
  }

  closeEffects(): void {
    this.accepting = false
  }

  retain(): void {
    this.closeEffects()
    this.uncertain = true
  }

  async confirmTrace<T>(write: () => Promise<T>): Promise<T> {
    try { return await write() } catch (cause) {
      this.retain()
      throw Object.assign(sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm the managed run trace'), { cause })
    }
  }

  async finish(waitForEffects = false): Promise<void> {
    this.closeEffects()
    clearInterval(this.heartbeat)
    if (this.uncertain || this.effects.size > 0) await this.coordinator.markUnknown(this.operation)
    if (this.uncertain) {
      if (waitForEffects) await Promise.allSettled(this.effects)
      throw sessionError('SESSION_STATE_UNKNOWN', 'Run ownership remains blocked pending reconciliation')
    }
    const release = async () => {
      await Promise.allSettled(this.effects)
      if (!await this.coordinator.release(this.operation)) {
        throw sessionError('SESSION_STATE_UNKNOWN', 'Cannot confirm release of run ownership')
      }
    }
    if (waitForEffects || this.effects.size === 0) await release()
    else void release().catch(() => { /* remain blocked pending trusted reconciliation */ })
  }
}
