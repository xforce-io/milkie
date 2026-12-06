import { isDeepStrictEqual } from 'node:util'
import type { Event } from './types.js'
import type { TerminalAppendResult } from './EventStore.js'

export function isNewEvent(events: readonly Event[], event: Event): boolean {
  const prior = events.filter(entry => entry.id === event.id)
  if (prior.length === 0) return true
  const normalized = JSON.parse(JSON.stringify(event)) as Event
  if (prior.some(entry => !isDeepStrictEqual(JSON.parse(JSON.stringify(entry)), normalized))) {
    throw Object.assign(new Error(`Conflicting Trace event ${event.runId}/${event.id}`), {
      code: 'SESSION_EVENT_CONFLICT',
    })
  }
  return false
}

export function managedTerminalStatus(events: readonly Event[], terminal: Event, startedId: string): TerminalAppendResult {
  if (terminal.type !== 'agent.run.completed') throw new TypeError('Expected a managed run terminal event')
  if (!events.some(event => event.id === startedId && event.type === 'agent.run.started')) return 'no_started'
  const prior = events.find(event => event.id === terminal.id)
  if (prior?.type === 'agent.run.completed') return 'existing'
  if (prior) isNewEvent(events, terminal) // A different kind occupies the reserved ID: collision, not a terminal.
  return 'appended'
}
