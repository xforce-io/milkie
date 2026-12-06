import type { IAtomicSessionStore } from '../types/store.js'

const COMMIT_SESSION = `
  local count = tonumber(ARGV[1])
  for i = 1, count do
    local exists = ARGV[2 * i] == '1'
    local current = redis.call('GET', KEYS[i])
    if (exists and current ~= ARGV[2 * i + 1]) or (not exists and current ~= false) then
      return 0
    end
  end
  local writes = {}
  for i = count + 1, #KEYS do
    writes[#writes + 1] = KEYS[i]
    writes[#writes + 1] = ARGV[count + i + 1]
  end
  if #writes > 0 then redis.call('MSET', unpack(writes)) end
  return 1
`

export interface RedisStoreOptions {
  host?:     string
  port?:     number
  db?:       number
  password?: string
  url?:      string
  path?:     string
  lazyConnect?:          boolean
  maxRetriesPerRequest?: number
  connectTimeout?:       number
  enableOfflineQueue?:   boolean
  retryStrategy?:        (times: number) => number | void | null
}

export class RedisStore implements IAtomicSessionStore {
  private client: import('ioredis').Redis | null = null
  private sessionClient?: import('ioredis').Redis
  private sessionConnecting?: Promise<void>
  private readonly options: RedisStoreOptions

  constructor(options: RedisStoreOptions = {}) {
    this.options = options
  }

  async init(): Promise<void> {
    const { Redis } = await import('ioredis')
    if (this.options.url) {
      this.client = new Redis(this.options.url, {
        lazyConnect:          this.options.lazyConnect,
        maxRetriesPerRequest: this.options.maxRetriesPerRequest,
        connectTimeout:       this.options.connectTimeout ?? 500,
        enableOfflineQueue:   this.options.enableOfflineQueue,
        retryStrategy:        this.options.retryStrategy,
      })
    } else {
      this.client = new Redis({
        path:     this.options.path,
        host:     this.options.host ?? 'localhost',
        port:     this.options.port ?? 6379,
        db:       this.options.db ?? 0,
        password: this.options.password,
        lazyConnect:          this.options.lazyConnect,
        maxRetriesPerRequest: this.options.maxRetriesPerRequest,
        connectTimeout:       this.options.connectTimeout ?? 500,
        enableOfflineQueue:   this.options.enableOfflineQueue,
        retryStrategy:        this.options.retryStrategy,
      })
    }
    this.client.on('error', () => undefined)
    if (this.options.lazyConnect) {
      await this.client.connect()
    }
  }

  async set(key: string, value: unknown, ttl?: number): Promise<void> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    const serialized = JSON.stringify(value)
    if (ttl) {
      await this.client.setex(key, ttl, serialized)
    } else {
      await this.client.set(key, serialized)
    }
  }

  async get(key: string): Promise<unknown> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    const raw = await this.client.get(key)
    if (raw === null) return undefined
    return JSON.parse(raw) as unknown
  }

  async compareAndSet(key: string, expected: unknown, value: unknown): Promise<boolean> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    const result = await this.client.eval(
      "if redis.call('GET', KEYS[1]) == ARGV[1] then redis.call('SET', KEYS[1], ARGV[2]); return 1 else return 0 end",
      1,
      key,
      JSON.stringify(expected),
      JSON.stringify(value),
    )
    return result === 1
  }

  async commitSession(
    checks: Parameters<IAtomicSessionStore['commitSession']>[0],
    writes: Parameters<IAtomicSessionStore['commitSession']>[1],
  ): Promise<boolean> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    if (!this.sessionClient) {
      // Retrying an unacknowledged CAS can turn a successful commit into an
      // apparent comparison failure. Bound the wait and let the coordinator
      // read back the mutation identity on the ordinary connection instead.
      this.sessionClient = this.client.duplicate({
        lazyConnect: true, autoResendUnfulfilledCommands: false, enableOfflineQueue: false, commandTimeout: 5_000,
      })
      this.sessionClient.on('error', () => undefined)
      this.sessionConnecting = this.sessionClient.connect().finally(() => { this.sessionConnecting = undefined })
    }
    await this.sessionConnecting
    const keys = [...checks.map(({ key }) => key), ...writes.map(({ key }) => key)]
    const expected = checks.flatMap(({ expected }) => expected === undefined ? ['0', ''] : ['1', JSON.stringify(expected)])
    const values = writes.map(({ value }) => {
      const serialized = JSON.stringify(value)
      if (serialized === undefined) throw new TypeError('Session writes require JSON values')
      return serialized
    })
    return await this.sessionClient.eval(COMMIT_SESSION, keys.length, ...keys, checks.length, ...expected, ...values) === 1
  }

  async delete(key: string): Promise<void> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    await this.client.del(key)
  }

  async exists(key: string): Promise<boolean> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    const count = await this.client.exists(key)
    return count > 0
  }

  async list(prefix: string): Promise<Array<{ key: string; value: unknown }>> {
    if (!this.client) throw new Error('RedisStore is not initialized')
    // SCAN (not KEYS) to avoid blocking on large keyspaces.
    const keys: string[] = []
    let cursor = '0'
    do {
      const [next, batch] = await this.client.scan(cursor, 'MATCH', `${prefix}*`, 'COUNT', 100)
      cursor = next
      keys.push(...batch)
    } while (cursor !== '0')
    if (keys.length === 0) return []
    const values = await this.client.mget(keys)
    const out: Array<{ key: string; value: unknown }> = []
    keys.forEach((key, i) => {
      const raw = values[i]
      if (raw !== null && raw !== undefined) out.push({ key, value: JSON.parse(raw) as unknown })
    })
    return out
  }

  async flushdb(): Promise<void> {
    if (!this.client) return
    await this.client.flushdb()
  }

  async disconnect(): Promise<void> {
    if (!this.client) return
    this.sessionClient?.disconnect()
    this.sessionClient = undefined
    this.client.disconnect()
    this.client = null
  }
}
