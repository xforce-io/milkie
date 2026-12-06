import { isDeepStrictEqual } from 'node:util'
import type { Event } from './types.js'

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
