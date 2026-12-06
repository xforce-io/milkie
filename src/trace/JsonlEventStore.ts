import { appendFileSync, closeSync, fstatSync, ftruncateSync, openSync, promises as fs, readFileSync, readSync } from 'fs'
import path from 'path'
import { randomUUID } from 'crypto'
import type { ICrashSafeEventStore, IIdempotentEventStore, IManagedRunEventStore, TerminalAppendResult } from './EventStore.js'
import { isNewEvent, managedTerminalStatus } from './eventIdentity.js'
import type { Event } from './types.js'
import {
  fsyncDirectory,
  fsyncStoreHierarchy,
  mkdirDurable,
} from './durableFs.js'

/**
 * Per-run JSONL file event store. Each run gets a `${runId}.jsonl` file
 * in `baseDir`; events are appended as JSON lines.
 *
 * Directory is created lazily on first write with durable parent fsync
 * (#227 crash-safe evidence). confirmRunDurable always fsyncs base parent.
 */
export class JsonlEventStore implements ICrashSafeEventStore, IIdempotentEventStore, IManagedRunEventStore {
  readonly durability = 'crash-safe' as const
  private dirEnsured = false

  constructor(private readonly baseDir: string) {}

  private fileFor(runId: string): string {
    if (!runId || /[/\\\0]/.test(runId) || runId === '.' || runId === '..') throw new TypeError('Invalid run ID')
    return path.join(this.baseDir, `${runId}.jsonl`)
  }

  private async ensureDir(): Promise<void> {
    if (this.dirEnsured) return
    await mkdirDurable(this.baseDir)
    this.dirEnsured = true
  }

  async append(event: Event): Promise<void> {
    await this.withRunFile(event.runId, fd => appendFileSync(fd, JSON.stringify(event) + '\n', 'utf8'))
  }

  async appendIfAbsent(event: Event): Promise<boolean> {
    return this.withRunFile(event.runId, fd => {
      if (!isNewEvent(this.parseEvents(readFileSync(fd, 'utf8')), event)) return false
      appendFileSync(fd, JSON.stringify(event) + '\n', 'utf8')
      return true
    })
  }

  async appendManagedTerminal(event: Event, startedId: string): Promise<TerminalAppendResult> {
    return this.withRunFile(event.runId, fd => {
      const status = managedTerminalStatus(this.parseEvents(readFileSync(fd, 'utf8')), event, startedId)
      if (status === 'appended') appendFileSync(fd, JSON.stringify(event) + '\n', 'utf8')
      return status
    })
  }

  private async withRunFile<T>(runId: string, update: (fd: number) => T): Promise<T> {
    await this.ensureDir()
    const { default: Database } = await import('better-sqlite3')
    const file = this.fileFor(runId)
    // The SQLite transaction is only the cross-process lock. The JSONL file
    // remains the source of truth, including after a process is killed.
    const lock = new Database(`${file}.lock.sqlite`)
    try {
      return lock.transaction(() => {
        const fd = openSync(file, 'a+')
        try {
          this.trimIncompleteTail(fd)
          return update(fd)
        } finally {
          closeSync(fd)
        }
      }).immediate()
    } finally {
      lock.close()
    }
  }

  private trimIncompleteTail(fd: number): void {
    const size = fstatSync(fd).size
    if (size === 0) return
    const buf = Buffer.allocUnsafe(Math.min(4096, size))
    for (let end = size; end > 0;) {
      const start = Math.max(0, end - buf.length)
      const read = readSync(fd, buf, 0, end - start, start)
      if (read !== end - start) throw new Error('Incomplete read of locked run log')
      const newline = buf.subarray(0, read).lastIndexOf(0x0a)
      if (newline !== -1) {
        const committed = start + newline + 1
        if (committed !== size) ftruncateSync(fd, committed)
        return
      }
      end = start
    }
    ftruncateSync(fd, 0)
  }

  private parseEvents(content: string): Event[] {
    return content.slice(0, content.lastIndexOf('\n') + 1).split('\n')
      .filter(line => line.trim().length > 0)
      .map(line => JSON.parse(line) as Event)
  }

  async readByRunId(runId: string): Promise<Event[]> {
    try {
      const content = await fs.readFile(this.fileFor(runId), 'utf-8')
      return this.parseEvents(content)
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return []
      throw err
    }
  }

  async readRange(runId: string, fromIndex: number, count?: number): Promise<Event[]> {
    const all = await this.readByRunId(runId)
    return count !== undefined
      ? all.slice(fromIndex, fromIndex + count)
      : all.slice(fromIndex)
  }

  /**
   * #227: fsync the run's JSONL file and the directory chain from baseDir
   * through the configured base parent so crash-safe finalization can treat
   * event evidence as durable across process takeover.
   */
  async confirmRunDurable(runId: string): Promise<void> {
    await this.ensureDir()
    const file = this.fileFor(runId)
    // Ensure the file is readable before confirming durability.
    let fh: fs.FileHandle | undefined
    try {
      fh = await fs.open(file, 'r')
      await fh.sync()
    } catch (err) {
      if (fh) {
        try { await fh.close() } catch { /* ignore */ }
      }
      throw err
    }
    await fh.close()

    // leaf == base for flat per-run files; always fsync base parent.
    await fsyncStoreHierarchy({
      leafDir: this.baseDir,
      baseDir: this.baseDir,
      syncDirectory: fsyncDirectory,
    })
  }

  async reconcileAbandonedRuns(): Promise<number> {
    await this.ensureDir()
    const files = await fs.readdir(this.baseDir)
    let reconciled = 0

    for (const file of files.filter(name => name.endsWith('.jsonl'))) {
      const runId = file.slice(0, -'.jsonl'.length)
      let events: Event[]
      try {
        events = await this.readByRunId(runId)
      } catch {
        continue
      }
      const started = events.find(event => event.type === 'agent.run.started')
      const completed = events.some(event => event.type === 'agent.run.completed')
      const parentId = started && typeof started.payload === 'object' && started.payload !== null
        ? (started.payload as { parentId?: unknown }).parentId
        : undefined
      if (!started || completed || parentId) continue

      await this.append({
        id:        randomUUID(),
        runId,
        type:      'agent.run.completed',
        actor:     'runtime',
        timestamp: Date.now(),
        payload: {
          status: 'interrupted',
          error: {
            code:      'RUN_ABANDONED',
            message:   'Run was abandoned before the service restarted.',
            phase:     'recovery',
            retryable: true,
          },
        },
      })
      reconciled++
    }

    return reconciled
  }
}
