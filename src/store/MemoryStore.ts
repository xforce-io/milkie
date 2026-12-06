import type { IAtomicSessionStore } from '../types/store.js'

interface Entry {
  value:   unknown
  expires: number | null
}

export class MemoryStore implements IAtomicSessionStore {
  private store: Map<string, Entry> = new Map()

  async set(key: string, value: unknown, ttl?: number): Promise<void> {
    this.store.set(key, {
      value,
      expires: ttl ? Date.now() + ttl * 1000 : null,
    })
  }

  async get(key: string): Promise<unknown> {
    return this.read(key, Date.now())
  }

  private read(key: string, now: number): unknown {
    const entry = this.store.get(key)
    if (!entry) return undefined
    if (entry.expires !== null && now >= entry.expires) {
      this.store.delete(key)
      return undefined
    }
    return entry.value
  }

  async compareAndSet(key: string, expected: unknown, value: unknown): Promise<boolean> {
    if (JSON.stringify(this.read(key, Date.now())) !== JSON.stringify(expected)) return false
    this.store.set(key, { value, expires: null })
    return true
  }

  async commitSession(
    checks: Parameters<IAtomicSessionStore['commitSession']>[0],
    writes: Parameters<IAtomicSessionStore['commitSession']>[1],
  ): Promise<boolean> {
    const now = Date.now()
    if (checks.some(({ key, expected }) => JSON.stringify(this.read(key, now)) !== JSON.stringify(expected))) return false
    const prepared = writes.map(({ key, value }) => ({ key, value: JSON.parse(JSON.stringify(value)) as unknown }))
    for (const { key, value } of prepared) this.store.set(key, { value, expires: null })
    return true
  }

  async delete(key: string): Promise<void> {
    this.store.delete(key)
  }

  async exists(key: string): Promise<boolean> {
    const entry = this.store.get(key)
    if (!entry) return false
    if (entry.expires !== null && Date.now() >= entry.expires) {
      this.store.delete(key)
      return false
    }
    return true
  }

  async list(prefix: string): Promise<Array<{ key: string; value: unknown }>> {
    const out: Array<{ key: string; value: unknown }> = []
    const now = Date.now()
    for (const [key, entry] of this.store) {
      if (!key.startsWith(prefix)) continue
      if (entry.expires !== null && now >= entry.expires) {
        this.store.delete(key)
        continue
      }
      out.push({ key, value: entry.value })
    }
    return out
  }

  clear(): void {
    this.store.clear()
  }
}
