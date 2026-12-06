import { Command, Option } from 'commander'
import fs from 'fs'
import path from 'path'
import { hostname, userInfo } from 'node:os'
import { Milkie } from '../runtime/Milkie.js'
import { JsonlEventStore } from '../trace/JsonlEventStore.js'
import { FileTraceObjectStore } from '../trace/TraceObjectStore.js'
import { regionReuseCounts } from '../trace/RegionContextView.js'
import { SQLiteStore } from '../store/SQLiteStore.js'
import { MemoryStore } from '../store/MemoryStore.js'
import { serveMain } from './serve.js'
import type { AgentResult } from '../types/common.js'

function toTerminalResult(result: AgentResult, contextId = result.contextId) {
  return {
    runId:         result.agentRunId,
    contextId,
    status:        result.status,
    lastOutput:    result.output,
    stopReason:    result.stopReason,
    ...(result.stopCode ? { stopCode: result.stopCode } : {}),
    partial:       result.partial,
    ...(result.checkpointId ? { checkpointId: result.checkpointId } : {}),
    artifacts:     result.artifacts,
  }
}

function toAgentRunError(result: AgentResult, contextId = result.contextId): {
  code: 'AGENT_RUN_ERROR'
  message: string
  status: 'error'
  runId: string
  contextId: string
  details?: AgentResult['error']
} {
  return {
    code:      'AGENT_RUN_ERROR',
    message:   result.error?.message ?? result.output ?? 'Agent run failed',
    status:    'error',
    runId:     result.agentRunId,
    contextId,
    ...(result.error ? { details: result.error } : {}),
  }
}

function emitAgentResult(result: AgentResult, stdout: string[], stderr: string[], contextId = result.contextId): number {
  stdout.push(JSON.stringify(toTerminalResult(result, contextId)) + '\n')
  if (result.status !== 'error') return 0
  stderr.push(JSON.stringify({ error: toAgentRunError(result, contextId) }) + '\n')
  return 1
}

function findMilkieDir(startDir: string): string | undefined {
  let dir = startDir
  while (true) {
    const candidate = path.join(dir, '.milkie')
    if (fs.existsSync(candidate)) return candidate
    const parent = path.dirname(dir)
    if (parent === dir) return undefined
    dir = parent
  }
}

/**
 * #144: resolve the trace root holding `runs/` (and `objects/`). An explicit
 * `--data-dir` — the same directory passed to `serve --data-dir`, where the
 * sidecar persisted `<dir>/runs/<runId>.jsonl` — takes precedence and bypasses
 * findMilkieDir (alfred's data-dir is not named `.milkie/`). Otherwise discover
 * the nearest `.milkie/` upward from cwd, preserving the original CLI behavior.
 */
function resolveTraceDir(dataDir: string | undefined): string {
  const dir = dataDir ? path.resolve(dataDir) : findMilkieDir(process.cwd())
  if (!dir) {
    throw new Error('no .milkie/ directory found upward from cwd (or pass --data-dir)')
  }
  return dir
}

/**
 * Build a Milkie instance with CLI defaults: persistent SQLite stateStore
 * (interrupt / resume survive across CLI processes), JsonlEventStore on
 * `.milkie/runs/`, and manifest auto-loaded.
 */
async function buildCliMilkie(): Promise<{ milkie: Milkie, stateStore: SQLiteStore }> {
  const milkieDir = findMilkieDir(process.cwd())
  if (!milkieDir) {
    throw new Error('no .milkie/ directory found upward from cwd')
  }
  const stateStore = new SQLiteStore({ path: path.join(milkieDir, 'state.sqlite') })
  await stateStore.init()
  const eventStore = new JsonlEventStore(path.join(milkieDir, 'runs'))
  const traceObjectStore = new FileTraceObjectStore(path.join(milkieDir, 'objects'))
  const milkie = new Milkie({ stateStore, eventStore, traceObjectStore })
  try {
    await milkie.loadManifest(path.join(milkieDir, 'agents.json'))
    return { milkie, stateStore }
  } catch (err) {
    stateStore.close()
    throw err
  }
}

async function withSessionData<T>(dataDir: string, action: (milkie: Milkie) => Promise<T>, allowEmpty = false): Promise<T> {
  const statePath = path.join(dataDir, 'state.sqlite')
  const existing = fs.statSync(statePath, { throwIfNoEntry: false })
  if (!existing && allowEmpty) return action(new Milkie({ stateStore: new MemoryStore() }))
  if (!existing?.isFile()) {
    throw new Error(`No existing state.sqlite in "${dataDir}"`)
  }
  const stateStore = new SQLiteStore({ path: statePath })
  await stateStore.init()
  try {
    return await action(new Milkie({ stateStore, eventStore: new JsonlEventStore(path.join(dataDir, 'runs')) }))
  } finally {
    stateStore.close()
  }
}

export interface MainResult {
  stdout:   string
  stderr:   string
  exitCode: number
}

/**
 * Programmatic entry to the milkie CLI. Returns captured stdout / stderr /
 * exit code instead of writing to process streams — makes the surface
 * unit-testable without spawning a child process. execution-sidecar is the
 * streaming exception: its JSON-RPC messages use process stdio directly.
 *
 * The real `bin` wrapper (src/cli/index.ts) is a thin shim that calls
 * `main(process.argv.slice(2))`, pipes the result to console, and exits.
 *
 * See `docs/superpowers/specs/2026-05-24-cli-surface-design.md` for the
 * verb surface this is implementing.
 */
export async function main(argv: string[]): Promise<MainResult> {
  const stdout: string[] = []
  const stderr: string[] = []
  let exitCode = 0

  const program = new Command()
  program
    .name('milkie')
    .exitOverride()   // commander throws CommanderError; we catch below
    .configureOutput({
      writeOut: (s) => { stdout.push(s) },
      writeErr: (s) => { stderr.push(s) },
    })

  program.command('execution-sidecar')
    .description('Run the versioned local execution protocol over stdio')
    .requiredOption('--data-dir <path>', 'absolute execution data directory')
    .requiredOption('--connection-file <path>', 'absolute host-prepared connection file')
    .action(async (opts: { dataDir: string; connectionFile: string }) => {
      const { runExecutionSidecarCli } = await import('../execution/sidecar-cli.js')
      const result = await runExecutionSidecarCli(['--data-dir', opts.dataDir, '--connection-file', opts.connectionFile])
      stdout.push(result.stdout); stderr.push(result.stderr); exitCode = result.exitCode
    })

  const agent = program.command('agent')

  agent
    .command('list')
    .description('List registered agents (loaded from .milkie/agents.json)')
    .action(async () => {
      // ephemeral: only lists manifest agents, no persistent state needed.
      const milkie = new Milkie({ stateStore: new MemoryStore() })
      await milkie.loadManifest()
      for (const id of milkie.listAgents()) {
        stdout.push(JSON.stringify({ id, source: 'manifest' }) + '\n')
      }
    })

  agent
    .command('run <agentId>')
    .description('Execute an agent and record its run')
    .option('--input <text>',      'inline input')
    .option('--input-file <path>', 'read input from file')
    .option('--goal <text>',       'agent goal (defaults to input)')
    .option('--context-id <id>',   'context id for later resume / interrupt')
    .action(async (agentId: string, opts: { input?: string, inputFile?: string, goal?: string, contextId?: string }) => {
      const input = opts.input ?? (opts.inputFile ? fs.readFileSync(opts.inputFile, 'utf-8') : '')
      const goal  = opts.goal  ?? input
      const { milkie, stateStore } = await buildCliMilkie()
      try {
        const result = await milkie.invoke({ agentId, goal, input, contextId: opts.contextId })
        exitCode = emitAgentResult(result, stdout, stderr)
      } finally {
        stateStore.close()
      }
    })

  agent
    .command('resume <contextId>')
    .description('Resume a paused agent from its latest checkpoint')
    .action(async (contextId: string) => {
      const { milkie, stateStore } = await buildCliMilkie()
      try {
        const result = await milkie.resumeContext(contextId)
        exitCode = emitAgentResult(result, stdout, stderr)
      } finally {
        stateStore.close()
      }
    })

  agent
    .command('interrupt <contextId>')
    .description('Signal a running agent to pause at its next turn boundary')
    .option('--run-id <id>', 'interrupt only this run')
    .option('--operation-id <id>', 'required for reusable run IDs')
    .option('--data-dir <path>', 'existing SQLite data directory; defaults to .milkie')
    .action(async (contextId: string, opts: { runId?: string; operationId?: string; dataDir?: string }) => {
      if (opts.operationId && !opts.runId) throw new Error('--operation-id requires --run-id')
      const result = await withSessionData(resolveTraceDir(opts.dataDir), milkie => opts.runId
        ? milkie.interruptRun(contextId, opts.runId, { operationId: opts.operationId }) : milkie.requestInterrupt(contextId), !opts.dataDir)
      stdout.push(JSON.stringify({ contextId, status: result === 'signaled' ? 'interrupt-signaled' : 'no-active-run' }) + '\n')
    })

  agent.command('state <contextId>')
    .description('Show the active operation and latest checkpoint of a session')
    .option('--data-dir <path>', 'existing SQLite data directory; defaults to .milkie')
    .action(async (contextId: string, opts: { dataDir?: string }) => {
      const state = await withSessionData(resolveTraceDir(opts.dataDir), milkie => milkie.getContextState(contextId), !opts.dataDir)
      stdout.push(JSON.stringify(state) + '\n')
    })

  agent.command('migrate-sessions')
    .description('Migrate an existing SQLite session data domain after stopping all old writers and backing up the domain')
    .requiredOption('--data-dir <path>', 'existing SQLite data directory')
    .action(async (opts: { dataDir: string }) => {
      const result = await withSessionData(path.resolve(opts.dataDir), milkie => milkie.migrateSessions({ confirmedStopped: true }))
      stdout.push(JSON.stringify(result) + '\n')
    })

  agent.command('reconcile <contextId>')
    .description('Release a single stopped session operation after verifying the original execution and its effects')
    .requiredOption('--data-dir <path>', 'existing SQLite data directory')
    .requiredOption('--operation-id <id>', 'the exact operation that has stopped')
    .requiredOption('--reason <reason>', 'stop evidence and external effects checked (no credentials)')
    .option('--confirmed-stopped', 'attest that the original execution has stopped')
    .action(async (contextId: string, opts: { dataDir: string; operationId: string; reason: string; confirmedStopped?: boolean }) => {
      const result = await withSessionData(path.resolve(opts.dataDir), milkie => milkie.reconcileSession({
        contextId, operationId: opts.operationId, reason: opts.reason, confirmedStopped: opts.confirmedStopped === true,
        actor: `${userInfo().username}@${hostname()}`,
      }))
      stdout.push(JSON.stringify(result) + '\n')
      if (result.status !== 'released' && result.status !== 'already_released') exitCode = 1
    })

  const trace = program.command('trace')

  trace
    .command('inspect <runId>')
    .description('Print every event in a recorded run as JSONL')
    .option('--include-children', 'also emit events from descendant sub-agent runs')
    .option('--data-dir <path>', 'read trace from <path>/runs (e.g. a serve --data-dir); else find .milkie/ upward from cwd')
    .action(async (runId: string, opts: { includeChildren?: boolean; dataDir?: string }) => {
      const milkieDir = resolveTraceDir(opts.dataDir)
      const runsDir = path.join(milkieDir, 'runs')
      const eventStore = new JsonlEventStore(runsDir)

      const runIds = [runId]
      if (opts.includeChildren) {
        const { findDescendantRuns } = await import('../trace/render/children.js')
        runIds.push(...(await findDescendantRuns(runsDir, runId)))
      }
      try {
        const { parseJsonlEvents, TraceInspectError } = await import('../trace/summarizeRun.js')
        const fsP = await import('fs/promises')
        for (const id of runIds) {
          const file = path.join(runsDir, `${id}.jsonl`)
          let content: string
          try {
            content = await fsP.readFile(file, 'utf-8')
          } catch {
            throw new TraceInspectError(`run JSONL is empty or missing: ${id}`)
          }
          const events = parseJsonlEvents(content)
          for (const event of events) stdout.push(JSON.stringify(event) + '\n')
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)
        const code = err && typeof err === 'object' && 'code' in err ? err.code : 'TRACE_INSPECT_INCOMPLETE'
        stderr.push(JSON.stringify({ error: { code, message } }) + '\n')
        exitCode = 1
      }
    })

  trace
    .command('summary <runId>')
    .description('Print a machine-readable summary of a recorded run as one JSON object')
    .option('--data-dir <path>', 'read trace from <path>/runs (e.g. a serve --data-dir); else find .milkie/ upward from cwd')
    .action(async (runId: string, opts: { dataDir?: string }) => {
      const milkieDir = resolveTraceDir(opts.dataDir)
      const runsDir = path.join(milkieDir, 'runs')
      try {
        const { parseJsonlEvents, summarizeRun, TraceInspectError } = await import('../trace/summarizeRun.js')
        const fsP = await import('fs/promises')
        const file = path.join(runsDir, `${runId}.jsonl`)
        let content: string
        try {
          content = await fsP.readFile(file, 'utf-8')
        } catch {
          throw new TraceInspectError(`run JSONL is empty or missing: ${runId}`)
        }
        const events = parseJsonlEvents(content)
        stdout.push(JSON.stringify(summarizeRun(events, runId)) + '\n')
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)
        const code = err && typeof err === 'object' && 'code' in err ? err.code : 'TRACE_INSPECT_INCOMPLETE'
        stderr.push(JSON.stringify({ error: { code, message } }) + '\n')
        exitCode = 1
      }
    })

  trace
    .command('render-html')
    .description('Render trace JSONL into a self-contained HTML report (reads --input file, writes HTML to stdout)')
    .requiredOption('--input <path>', 'JSONL file produced by `trace inspect` (or any equivalent source)')
    .action(async (opts: { input: string }) => {
      const { renderHtml } = await import('../trace/render/html.js')
      const content = fs.readFileSync(opts.input, 'utf-8')
      const events = content.split('\n')
        .filter(l => l.length > 0)
        .map(l => JSON.parse(l))
      stdout.push(renderHtml(events))
    })

  trace
    .command('report <runId>')
    .description('Render <runId> (and any descendant sub-agent runs) as a self-contained HTML report to stdout')
    .option('--data-dir <path>', 'read trace from <path>/runs (e.g. a serve --data-dir); else find .milkie/ upward from cwd')
    .action(async (runId: string, opts: { dataDir?: string }) => {
      const milkieDir = resolveTraceDir(opts.dataDir)
      const runsDir = path.join(milkieDir, 'runs')
      const eventStore = new JsonlEventStore(runsDir)
      const { findDescendantRuns } = await import('../trace/render/children.js')
      const { renderViewer } = await import('../trace/render/viewer.js')

      const runIds = [runId, ...(await findDescendantRuns(runsDir, runId))]
      const events = []
      for (const id of runIds) events.push(...(await eventStore.readByRunId(id)))

      const traceObjectStore = new FileTraceObjectStore(path.join(milkieDir, 'objects'))
      const regionContent = new Map<string, string>()
      for (const h of regionReuseCounts(events).keys()) {
        const c = await traceObjectStore.getCanonical(h)
        if (c !== undefined) regionContent.set(h, c)
      }

      stdout.push(renderViewer(events, { regionContent }))
    })

  trace
    .command('execution <runId>')
    .description('Project <runId> into execution-timeline JSON (steps with cache health + region composition) to stdout')
    .option('--data-dir <path>', 'read trace from <path>/runs (e.g. a serve --data-dir); else find .milkie/ upward from cwd')
    .action(async (runId: string, opts: { dataDir?: string }) => {
      const milkieDir = resolveTraceDir(opts.dataDir)
      const runsDir = path.join(milkieDir, 'runs')
      const eventStore = new JsonlEventStore(runsDir)
      const { buildExecutionProjection } = await import('../trace/diagnostics/buildExecutionProjection.js')

      const events = await eventStore.readByRunId(runId)

      const traceObjectStore = new FileTraceObjectStore(path.join(milkieDir, 'objects'))
      const regionContent = new Map<string, string>()
      for (const h of regionReuseCounts(events).keys()) {
        const c = await traceObjectStore.getCanonical(h)
        if (c !== undefined) regionContent.set(h, c)
      }

      stdout.push(JSON.stringify(buildExecutionProjection(events, { regionContent })) + '\n')
    })

  trace
    .command('replay <runId>')
    .description('Replay a recorded run from <data-dir or .milkie>/runs/<runId>.jsonl')
    .option('--data-dir <path>', 'read trace from <path>/runs (e.g. a serve --data-dir); else find .milkie/ upward from cwd')
    .action(async (runId: string, opts: { dataDir?: string }) => {
      const milkieDir = resolveTraceDir(opts.dataDir)
      const eventStore = new JsonlEventStore(path.join(milkieDir, 'runs'))
      const traceObjectStore = new FileTraceObjectStore(path.join(milkieDir, 'objects'))
      // ephemeral: replay is deterministic from the event log, no persistent state needed.
      const milkie = new Milkie({ stateStore: new MemoryStore(), eventStore, traceObjectStore })
      await milkie.loadManifest(path.join(milkieDir, 'agents.json'))
      const result = await milkie.replay(runId)
      stdout.push(JSON.stringify({
        newRunId: runId,
        status:   result.status,
        output:   result.output,
      }) + '\n')
    })

  program
    .command('serve')
    .description('Run an HTTP + SSE server driving an agent (for external process integration, e.g. alfred). Foreground process; SIGTERM / closing stdin shuts it down.')
    .requiredOption('--agent <file>', 'agent definition file (.md with frontmatter)')
    .requiredOption('--port <port>', 'port to listen on (0 = OS-assigned)', v => parseInt(v, 10))
    .option('--host <host>', 'host/interface to bind', '127.0.0.1')
    .addOption(new Option('--state-store <kind>', 'persistence backend (#130: sqlite is restart-recoverable)').choices(['memory', 'sqlite']).default('memory'))
    .option('--data-dir <path>', 'stable directory for sqlite state + jsonl events (required with --state-store sqlite)')
    .action(async (opts: { agent: string; port: number; host: string; stateStore: 'memory' | 'sqlite'; dataDir?: string }) => {
      await serveMain({ agent: opts.agent, port: opts.port, host: opts.host, stateStore: opts.stateStore, dataDir: opts.dataDir })
    })

  try {
    await program.parseAsync(argv, { from: 'user' })
  } catch (err) {
    if (err && typeof err === 'object' && 'exitCode' in err) {
      // CommanderError from --help / --version / unknown command / bad arg.
      // commander already wrote help or error text through writeOut/writeErr.
      exitCode = (err as { exitCode: number }).exitCode
    } else {
      const msg = err instanceof Error ? err.message : String(err)
      const causeCode = (err as { code?: string } | null)?.code
      const code = causeCode && /^(?:CONTEXT_BUSY|CHECKPOINT_NOT_FOUND|INTERRUPT_TARGET_INCOMPLETE|SESSION_[A-Z_]+)$/.test(causeCode) ? causeCode : 'CLI_ERROR'
      stderr.push(JSON.stringify({ error: { code, message: msg } }) + '\n')
      exitCode = 1
    }
  }

  return { stdout: stdout.join(''), stderr: stderr.join(''), exitCode }
}
