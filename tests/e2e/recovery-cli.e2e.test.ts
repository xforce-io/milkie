/** Real CLI entry and real serve process against a loopback-only model endpoint. */
import http from 'http'
import type { AddressInfo } from 'net'
import { spawn, type ChildProcess } from 'child_process'
import fs from 'fs'
import path from 'path'
import os from 'os'

const entry = path.resolve(__dirname, '../../dist/cli/index.js')
function stop(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve()
  return new Promise(resolve => {
    const timer = setTimeout(() => child.kill('SIGKILL'), 3000)
    child.once('exit', () => { clearTimeout(timer); resolve() })
    child.kill('SIGTERM')
  })
}

test('CLI run/interrupt/resume and real serve preserve independent recovery records and terminal fields', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'milkie-recovery-cli-'))
  let mode: 'loop' | 'text' = 'loop'
  let requests = 0
  let nextModel: (() => Promise<void>) | undefined
  function holdNextModel() {
    let entered!: () => void, release!: () => void
    const ready = new Promise<void>(resolve => { entered = resolve })
    const gate = new Promise<void>(resolve => { release = resolve })
    nextModel = async () => { entered(); await gate }
    return { ready, release }
  }
  const model = http.createServer((req, res) => {
    let body = ''
    req.on('data', chunk => { body += chunk })
    req.on('end', async () => {
      requests++
      const hold = nextModel
      nextModel = undefined
      await hold?.()
      const stream = JSON.parse(body).stream
      const call = { id: 'think-1', type: 'function', function: { name: 'think', arguments: '{"thoughts":"fixture"}' } }
      if (stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        const delta = mode === 'loop' ? { tool_calls: [{ index: 0, ...call }] } : { content: 'done' }
        res.write(`data: ${JSON.stringify({ id: 'fixture', choices: [{ index: 0, delta, finish_reason: null }] })}\n\n`)
        res.write(`data: ${JSON.stringify({ id: 'fixture', choices: [{ index: 0, delta: {}, finish_reason: mode === 'loop' ? 'tool_calls' : 'stop' }] })}\n\n`)
        res.end('data: [DONE]\n\n')
      } else {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ id: 'fixture', choices: [{ index: 0, message: mode === 'loop'
          ? { role: 'assistant', content: null, tool_calls: [call] } : { role: 'assistant', content: 'done' },
          finish_reason: mode === 'loop' ? 'tool_calls' : 'stop' }] }))
      }
    })
  })
  await new Promise<void>(resolve => model.listen(0, '127.0.0.1', resolve))
  const baseUrl = `http://127.0.0.1:${(model.address() as AddressInfo).port}/v1`
  const env = { ...process.env, OPENAI_API_KEY: 'fixture', VOLCENGINE_TOKEN: 'fixture', VOLCENGINE_API_BASE: baseUrl, LOG_LEVEL: 'silent' }
  const dataDir = path.join(dir, '.milkie')
  fs.mkdirSync(dataDir)
  const agentFile = path.join(dir, 'worker.md')
  fs.writeFileSync(agentFile, `---\nagentId: worker\nfsm:\n  states:\n    - name: react\n      type: llm\n      max_iterations: 1\nmodel:\n  provider: fixture\n  model: fixture\n  adapter: openai-compatible\n  baseUrl: ${baseUrl}\n---\nfixture`)
  fs.writeFileSync(path.join(dataDir, 'agents.json'), JSON.stringify({ agents: [{ id: 'worker', file: '../worker.md' }] }))
  const children: ChildProcess[] = []
  async function cli(args: string[]) {
    const proc = spawn(process.execPath, [entry, ...args], { cwd: dir, env, stdio: ['pipe', 'pipe', 'pipe'] })
    children.push(proc)
    return new Promise<{ code: number | null; stdout: string; stderr: string }>((resolve, reject) => {
      let stdout = '', stderr = ''
      const timer = setTimeout(() => { proc.kill('SIGKILL'); reject(new Error('CLI timeout')) }, 15000)
      proc.stdout.on('data', b => { stdout += b.toString() })
      proc.stderr.on('data', b => { stderr += b.toString() })
      proc.once('error', e => { clearTimeout(timer); reject(e) })
      proc.once('exit', code => { clearTimeout(timer); resolve({ code, stdout, stderr }) })
      proc.stdin.end()
    })
  }
  const events = (id: string) => fs.readFileSync(path.join(dataDir, 'runs', `${id}.jsonl`), 'utf8').trim().split('\n').map(s => JSON.parse(s))
  function appendUnpublishedCheckpoint(frame: Record<string, unknown>) {
    const id = String(frame.runId)
    const file = path.join(dataDir, 'runs', `${id}.jsonl`)
    const published = events(id).find(event => event.type === 'agent.checkpoint' && event.payload.checkpoint.checkpointId === frame.checkpointId)
    expect(published).toBeDefined()
    const checkpoint = { ...published.payload.checkpoint,
      checkpointId: `checkpoint:v1:${id}:unpublished`, goal: 'must not restore this goal' }
    // No writer is active. This models a trace append whose publication did not happen.
    fs.appendFileSync(file, JSON.stringify({ ...published, id: 'unpublished', payload: { checkpoint } }) + '\n')
  }
  function assertTerminal(frame: Record<string, unknown>) {
    const terminal = events(String(frame.runId)).find(e => e.type === 'agent.run.completed').payload
    for (const key of ['status', 'stopReason', 'stopCode', 'partial', 'checkpointId', 'artifacts']) expect(frame[key]).toEqual(terminal[key])
  }
  try {
    const first = await cli(['agent', 'run', 'worker', '--input', 'i', '--context-id', 'cli-case'])
    expect(first.code).toBe(0)
    const original = JSON.parse(first.stdout)
    expect(original.stopReason).toBe('budget_exhausted')
    assertTerminal(original)
    appendUnpublishedCheckpoint(original)
    expect(JSON.parse((await cli(['agent', 'interrupt', 'cli-case'])).stdout).status).toBe('no-active-run')
    const cliHold = holdNextModel()
    const pendingCli = cli(['agent', 'resume', 'cli-case'])
    try {
      await cliHold.ready
      const state = JSON.parse((await cli(['agent', 'state', 'cli-case'])).stdout)
      expect(state.latestCheckpoint.runId).toBe(original.runId)
      const id = state.activeOperation.runId
      expect(id).not.toBe(original.runId)
      const calls = requests
      const rival = await cli(['agent', 'run', 'worker', '--context-id', 'cli-case', '--input', 'rival'])
      expect(rival.code).toBe(1)
      expect(JSON.parse(rival.stderr).error.code).toBe('CONTEXT_BUSY')
      expect(requests).toBe(calls)
      expect(JSON.parse((await cli(['agent', 'interrupt', 'cli-case', '--run-id', original.runId])).stdout).status).toBe('no-active-run')
      const interrupted = await cli(['agent', 'interrupt', 'cli-case', '--run-id', id])
      expect(interrupted.code).toBe(0)
      expect(JSON.parse(interrupted.stdout).status).toBe('interrupt-signaled')
    } finally { cliHold.release() }
    const paused = JSON.parse((await pendingCli).stdout)
    expect(paused.runId).not.toBe(original.runId)
    expect(paused.stopReason).toBe('interrupted')
    expect(events(paused.runId).find(e => e.type === 'agent.run.started').payload)
      .toMatchObject({ resumedFromCheckpointId: original.checkpointId, goal: 'i' })
    assertTerminal(paused)
    mode = 'text'
    const resumed = JSON.parse((await cli(['agent', 'resume', 'cli-case'])).stdout)
    expect(resumed.stopReason).toBe('model_stop')
    expect(events(resumed.runId).find(e => e.type === 'agent.run.started').payload).toMatchObject({ previousRunId: paused.runId, resumedFromCheckpointId: paused.checkpointId })
    assertTerminal(resumed)

    const proc = spawn(process.execPath, [entry, 'serve', '--agent', agentFile, '--port', '0', '--state-store', 'sqlite', '--data-dir', dataDir], { cwd: dir, env, stdio: ['pipe', 'pipe', 'pipe'] })
    children.push(proc)
    const port = await new Promise<number>((resolve, reject) => {
      let output = ''
      const timer = setTimeout(() => reject(new Error(`serve timeout: ${output}`)), 15000)
      proc.stdout.on('data', b => { output += b.toString(); const m = output.match(/MILKIE_SERVE_READY (\d+)/); if (m) { clearTimeout(timer); resolve(Number(m[1])) } })
      proc.stderr.on('data', b => { output += b.toString() })
      proc.once('error', e => { clearTimeout(timer); reject(e) })
      proc.once('exit', code => { clearTimeout(timer); reject(new Error(`serve exited ${code}: ${output}`)) })
    })
    const base = `http://127.0.0.1:${port}`
    expect(await (await fetch(base + '/health')).json()).toEqual({ ok: true })
    const post = (route: string, fields = {}) => fetch(base + route, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ contextId: 'http-case', input: 'i', ...fields }), signal: AbortSignal.timeout(10000) })
    async function turn(route: string) {
      const response = await post(route)
      expect(response.status).toBe(200)
      const frames = (await response.text()).split('\n\n').filter(s => s.startsWith('event: agent.run.completed\n'))
      expect(frames).toHaveLength(1)
      const frame = JSON.parse(frames[0]!.split('\ndata: ')[1]!)
      assertTerminal(frame)
      return frame
    }
    mode = 'loop'
    const httpFirst = await turn('/chat')
    expect(httpFirst.stopReason).toBe('budget_exhausted')
    appendUnpublishedCheckpoint(httpFirst)
    const exported = await (await post('/session/export')).json()
    expect(await (await post('/interrupt')).json()).toMatchObject({ signaled: false })
    const httpHold = holdNextModel()
    const pendingHttp = turn('/resume')
    try {
      await httpHold.ready
      const state = await (await post('/context/state')).json() as {
        latestCheckpoint: { runId: string }; activeOperation: { runId: string }
      }
      expect(state.latestCheckpoint.runId).toBe(httpFirst.runId)
      const id = state.activeOperation.runId
      expect(id).not.toBe(httpFirst.runId)
      const calls = requests
      const rejection = await (await post('/chat')).text()
      expect([...rejection.matchAll(/^event: (.+)$/gm)].map(match => match[1])).toEqual(['error', 'agent.run.completed'])
      expect(rejection).toContain('CONTEXT_BUSY')
      expect(rejection).not.toContain(id)
      expect(requests).toBe(calls)
      const importWhileBusy = await post('/session/import', { session: exported, expectedLatestRunId: 'not-current' })
      expect(importWhileBusy.status).toBe(409)
      expect(await importWhileBusy.json()).toMatchObject({ code: 'CONTEXT_BUSY' })
      expect(await (await post('/interrupt', { runId: httpFirst.runId })).json()).toMatchObject({ signaled: false })
      expect(await (await post('/interrupt', { runId: id })).json()).toMatchObject({ signaled: true })
      expect(await (await post('/context/state')).json()).toMatchObject({ exists: true, interruptSignaled: true })
    } finally { httpHold.release() }
    const pausedHttp = await pendingHttp
    expect(pausedHttp.stopReason).toBe('interrupted')
    expect(events(pausedHttp.runId).find(e => e.type === 'agent.run.started').payload)
      .toMatchObject({ resumedFromCheckpointId: httpFirst.checkpointId, goal: 'continue' })
    mode = 'text'
    const httpResumed = await turn('/resume')
    expect(httpResumed.stopReason).toBe('model_stop')
    expect(httpResumed.runId).not.toBe(httpFirst.runId)
    const outdated = await post('/session/import', { session: exported, expectedLatestRunId: httpFirst.runId })
    expect(outdated.status).toBe(409)
    expect(await outdated.json()).toMatchObject({ code: 'SESSION_IMPORT_CONFLICT' })
    const imported = await post('/session/import', { session: exported, expectedLatestRunId: httpResumed.runId })
    expect(imported.status).toBe(200)
    expect(await imported.json()).toMatchObject({ contextId: 'http-case', conditionApplied: true })
    expect(await (await post('/context/state')).json()).toMatchObject({ latestCheckpoint: { runId: httpFirst.runId } })
    expect(requests).toBeGreaterThanOrEqual(4)
  } finally {
    await Promise.all(children.map(stop))
    model.closeAllConnections()
    await new Promise<void>(resolve => model.close(() => resolve()))
    fs.rmSync(dir, { recursive: true, force: true })
  }
}, 60000)
