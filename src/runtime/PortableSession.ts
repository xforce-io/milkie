import { isDeepStrictEqual } from 'node:util'
import type { Event, AgentSpawnedPayload, AgentRunStartedPayload } from '../trace/types.js'
import type { IEventStore } from '../trace/EventStore.js'
import { traceCheckpointId } from '../trace/eventIdentity.js'
import type { JSONValue } from '../types/common.js'
import type { AgentCheckpoint } from '../types/store.js'
import { sessionError, type CheckpointReference } from './SessionCoordinator.js'

/**
 * #84: a portable, serialisable snapshot of a session (one contextId), suitable
 * for alfred's persistence layer to store and later re-inject into a fresh Milkie.
 *
 * The event log is the single source of truth (#73): the snapshot bundles the
 * run-tree's events (the latest checkpointed run plus its sub-agent descendants),
 * the context's persistent vars (#83, which live in the stateStore — not the
 * event log — so they are captured separately), and a versioned manifest.
 *
 * Multi-turn note: a context's "history" is carried forward into the latest run's
 * checkpoint (regions/working-memory). The previousRunId chain is also bundled
 * so previously returned checkpoint IDs remain resolvable after import, and
 * session history and resume provenance do not acquire missing ancestors.
 */
export interface PortableSession {
  manifest: {
    schemaVersion: 1
    contextId:     string
    agentId:       string
    latestRunId:   string
    latestCheckpointId?: string
    exportedAt:    number
  }
  events:    Event[]
  /** Positions in the original, unprojected events. */
  rootCheckpointTail?: Array<{ position: number; event: Event }>
  variables: Record<string, JSONValue>
}

/** The schema version this build emits and is able to import. */
export const PORTABLE_SESSION_SCHEMA_VERSION = 1

function checkpointOf(event: Event | undefined): AgentCheckpoint | undefined {
  if (event?.type !== 'agent.checkpoint') return undefined
  const checkpoint = (event.payload as { checkpoint?: AgentCheckpoint } | null)?.checkpoint
  return checkpoint?.meta && checkpoint.context ? checkpoint : undefined
}

function lastCheckpointIndex(events: Event[], runId: string, matches: (event: Event) => boolean): number {
  for (let i = events.length - 1; i >= 0; i--) {
    const event = events[i]!
    if (event.runId === runId && event.type === 'agent.checkpoint' && matches(event)) return i
  }
  return -1
}

/** Older readers use the last visible root checkpoint. Hide only the later
 * root checkpoint events from that view, without modifying the source Trace. */
export function projectPortableRunTree(tree: Event[], latest: CheckpointReference): {
  checkpoint: AgentCheckpoint
  latestCheckpointId?: string
  events: Event[]
  rootCheckpointTail?: NonNullable<PortableSession['rootCheckpointTail']>
} {
  const published = lastCheckpointIndex(tree, latest.runId, event =>
    'checkpointId' in latest ? checkpointOf(event)?.checkpointId === latest.checkpointId
      : 'eventId' in latest && event.id === latest.eventId)
  const checkpoint = checkpointOf(tree[published])
  if (!checkpoint) throw sessionError('SESSION_STATE_UNKNOWN', 'The published checkpoint is missing from the event store')
  const events: Event[] = []
  const rootCheckpointTail: NonNullable<PortableSession['rootCheckpointTail']> = []
  for (const [position, event] of tree.entries()) {
    if (position > published && event.runId === latest.runId && event.type === 'agent.checkpoint') {
      rootCheckpointTail.push({ position, event })
    } else {
      events.push(event)
    }
  }
  return {
    checkpoint, events,
    ...(checkpoint.checkpointId ? { latestCheckpointId: checkpoint.checkpointId } : {}),
    ...(rootCheckpointTail.length ? { rootCheckpointTail } : {}),
  }
}

/** Resolve v1's implicit position inside the package, not in the destination
 * log. Restore hidden events to their original order for a new reader. */
export function preparePortableSession(input: PortableSession): {
  contextId: string
  reference: CheckpointReference
  events: Event[]
  variables: PortableSession['variables']
} {
  const session = JSON.parse(JSON.stringify(input)) as PortableSession
  const invalid = (message: string): never => { throw sessionError('INVALID_PORTABLE_SESSION', message) }
  if (session?.manifest?.schemaVersion !== PORTABLE_SESSION_SCHEMA_VERSION) {
    invalid(`Unsupported portable session schemaVersion ${session?.manifest?.schemaVersion}; this build imports v1`)
  }
  const { contextId, latestRunId, latestCheckpointId } = session.manifest
  if (typeof contextId !== 'string' || !contextId || typeof latestRunId !== 'string' || !latestRunId
    || !Array.isArray(session.events) || !session.variables || typeof session.variables !== 'object' || Array.isArray(session.variables)
    || (session.rootCheckpointTail !== undefined && !Array.isArray(session.rootCheckpointTail))) {
    invalid('Invalid portable session manifest, events or variables')
  }
  const seen = new Map<string, Event>()
  const snapshots = new Map<string, string>()
  function validateEvent(event: Event) {
    if (typeof event?.runId !== 'string' || !event.runId || /[/\\\0]/.test(event.runId) || event.runId === '.' || event.runId === '..'
      || typeof event.id !== 'string' || !event.id || typeof event.type !== 'string'
      || (event.type === 'agent.checkpoint' && !checkpointOf(event))) {
      invalid('Invalid portable session event')
    }
    const key = JSON.stringify([event.runId, event.id])
    // An original v1 consumer could preserve identical duplicates after a
    // repeated import. They denote the same event, not multiple identities.
    const existing = seen.get(key)
    if (existing && !isDeepStrictEqual(existing, event)) invalid('Conflicting portable session event ID')
    seen.set(key, event)
    const checkpointId = traceCheckpointId(event)
    if (checkpointId) {
      const snapshotKey = JSON.stringify([event.runId, checkpointId])
      const previous = snapshots.get(snapshotKey)
      if (previous !== undefined && previous !== event.id) invalid('Conflicting portable session checkpoint ID')
      snapshots.set(snapshotKey, event.id)
    }
  }
  for (const event of session.events) validateEvent(event)
  const published = lastCheckpointIndex(session.events, latestRunId, () => true)
  const selected = session.events[published]
  const checkpoint = checkpointOf(selected)
  if (!selected || !checkpoint) return invalid('Portable session has no root checkpoint')
  if (latestCheckpointId !== undefined && (!latestCheckpointId || latestCheckpointId !== checkpoint.checkpointId)) {
    invalid('Portable session exact reference disagrees with its v1 checkpoint view')
  }

  const tail = session.rootCheckpointTail ?? []
  const total = session.events.length + tail.length
  let prior = published
  for (const entry of tail) {
    if (!entry || !Number.isSafeInteger(entry.position) || entry.position <= prior || entry.position >= total
      || entry.event?.runId !== latestRunId || entry.event.type !== 'agent.checkpoint') {
      invalid('Invalid portable session root checkpoint tail')
    }
    validateEvent(entry.event)
    prior = entry.position
  }
  const events: Event[] = []
  let visibleIndex = 0
  let tailIndex = 0
  for (let position = 0; position < total; position++) {
    const entry = tail[tailIndex]
    if (entry?.position === position) {
      events.push(entry.event)
      tailIndex++
    } else {
      events.push(session.events[visibleIndex++]!)
    }
  }
  return {
    contextId, events, variables: session.variables,
    reference: checkpoint.checkpointId
      ? { runId: latestRunId, checkpointId: checkpoint.checkpointId }
      : { runId: latestRunId, eventId: selected.id },
  }
}

/**
 * Collect a run, its session predecessors and sub-agent descendants in breadth-first order.
 * Descendants are discovered from `agent.spawned` events (each carries the
 * child's independent runId). Cycles/duplicates are guarded by a visited set.
 */
export async function collectRunTree(
  eventStore: IEventStore,
  rootRunId:  string,
): Promise<Event[]> {
  const visited = new Set<string>()
  const queue: string[] = [rootRunId]
  const events: Event[] = []
  while (queue.length > 0) {
    const runId = queue.shift()!
    if (visited.has(runId)) continue
    visited.add(runId)
    const runEvents = await eventStore.readByRunId(runId)
    for (const e of runEvents) {
      events.push(e)
      // Preserve earlier returned checkpoint IDs and session provenance on export.
      if (e.type === 'agent.run.started') {
        const previousRunId = (e.payload as AgentRunStartedPayload).previousRunId
        if (previousRunId && !visited.has(previousRunId)) queue.push(previousRunId)
      }
      if (e.type === 'agent.spawned') {
        const childRunId = (e.payload as AgentSpawnedPayload).childRunId
        if (childRunId && !visited.has(childRunId)) queue.push(childRunId)
      }
    }
  }
  return events
}
