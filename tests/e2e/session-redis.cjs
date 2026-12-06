// Run after npm run build: node tests/e2e/session-redis.cjs /path/to/redis-server
// Uses only a private Unix socket and an empty temporary AOF directory.
const assert = require('node:assert/strict')
const { fork, spawn, execFileSync } = require('node:child_process')
const { once } = require('node:events')
const fs = require('node:fs')
const net = require('node:net')
const os = require('node:os')
const path = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { Redis } = require('ioredis')
const { Milkie, RedisStore, JsonlEventStore } = require('../../dist/index.js')

const contextId = 'shared'
const request = { contextId, agentId: 'probe', goal: 'single writer', input: 'test' }

async function worker(socket, trace, hold) {
  const stateStore = new RedisStore({ path: socket, lazyConnect: true, enableOfflineQueue: false, retryStrategy: () => null })
  await stateStore.init()
  const eventStore = new JsonlEventStore(trace)
  let calls = 0
  const milkie = new Milkie({ stateStore, eventStore, gateway: {
    async complete() {
      ++calls
      if (hold) { process.send({ phase: 'model' }); await once(process, 'message') }
      return { content: [{ type: 'text', text: 'done' }], toolCalls: [], finishReason: 'end_turn' }
    },
  } })
  milkie.registerAgent({ agentId: 'probe', version: '1', systemPrompt: 'probe',
    model: { provider: 'stub', model: 'stub', adapter: 'stub' }, fsm: { states: [{ name: 'loop', type: 'llm' }] } })
  const send = result => process.send({ calls, ...result })
  try {
    process.send({ phase: 'ready' })
    const [command] = await once(process, 'message')
    if (command.type === 'run') send({ result: await milkie.invoke(request) })
    if (command.type === 'state') send({ state: await milkie.getContextState(command.fields?.contextId ?? contextId) })
    if (command.type === 'reconcile') send({ recovery: await milkie.reconcileSession({ contextId, ...command.fields }) })
    if (command.type === 'import') {
      const bundle = await milkie.exportSession(contextId)
      await milkie.setContextVar(contextId, 'included', 'old', 90)
      await milkie.setContextVar(contextId, 'untouched', 'stay', 90)
      await milkie.importSession({ ...bundle, variables: { included: 'new' } }, { expectedLatestRunId: bundle.manifest.latestRunId })
      send({ variables: await milkie.listContextVars(contextId) })
    }
    if (command.type === 'import-shared') {
      const bundle = await milkie.exportSession(contextId)
      bundle.manifest.contextId = command.fields.contextId
      bundle.events.push({ id: 'shared-preparation', runId: bundle.manifest.latestRunId,
        type: 'clock.read', actor: 'test', timestamp: 0, payload: { value: command.fields.value } })
      send({ imported: await milkie.importSession(bundle) })
    }
  } catch (error) { send({ code: error.code, message: error.message }) }
  finally { await stateStore.disconnect(); process.disconnect() }
}

async function main(binary) {
  assert.ok(binary, 'Pass the path to redis-server explicitly')
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mk-285-'))
  const socket = path.join(dir, 'r.sock'), trace = path.join(dir, 'runs')
  const children = []
  function track(child) {
    const done = once(child, 'exit')
    children.push({ child, done })
    return { child, done }
  }
  async function redis() {
    fs.rmSync(socket, { force: true }) // stale socket in this test's own directory after SIGKILL
    const server = track(spawn(binary, ['--port', '0', '--unixsocket', socket, '--dir', dir, '--save', '',
      '--appendonly', 'yes', '--appendfsync', 'always', '--no-appendfsync-on-rewrite', 'no', '--maxmemory-policy', 'noeviction'],
    { stdio: ['ignore', 'ignore', 'inherit'] }))
    for (let i = 0; i < 100 && server.child.exitCode === null; i++) {
      const ready = await new Promise(resolve => {
        const client = net.connect(socket, () => { client.end(); resolve(true) })
        client.once('error', () => resolve(false))
      })
      if (ready) return server
      await delay(25)
    }
    throw Error('Temporary Redis did not start')
  }
  async function client(hold = false) {
    const { child, done } = track(fork(__filename, ['worker', socket, trace, String(hold)]))
    const next = () => Promise.race([
      once(child, 'message', { signal: AbortSignal.timeout(12000) }).then(([value]) => value),
      done.then(exit => { throw Error(`SDK worker exited: ${exit}`) }),
    ])
    assert.equal((await next()).phase, 'ready')
    return { child, done, async request(type, fields) { const reply = next(); child.send({ type, fields }); return reply } }
  }
  const ask = async (type, fields) => (await client()).request(type, fields)
  try {
    const server = await redis()
    const contenders = await Promise.all([client(true), client(true)])
    const competition = await Promise.all(contenders.map(peer => peer.request('run')))
    const winners = competition.flatMap((reply, index) => reply.phase === 'model' ? [contenders[index]] : [])
    assert.equal(winners.length, 1)
    const [holder] = winners
    const active = (await ask('state')).state.activeOperation
    assert.equal(active.owner.pid, holder.child.pid)
    const liveRival = competition.find(reply => reply.phase !== 'model')
    assert.equal(liveRival.code, 'CONTEXT_BUSY')
    assert.equal(liveRival.calls, 0)
    const raw = () => fs.readFileSync(path.join(trace, `${active.runId}.jsonl`), 'utf8').trim().split('\n').map(JSON.parse)
    holder.child.kill('SIGKILL')
    assert.deepEqual(await holder.done, [null, 'SIGKILL'])
    server.child.kill('SIGKILL')
    assert.deepEqual(await server.done, [null, 'SIGKILL'])
    await redis()
    assert.equal((await ask('state')).state.activeOperation.operationId, active.operationId)
    const restartedRival = await ask('run')
    assert.equal(restartedRival.code, 'CONTEXT_BUSY')
    assert.equal(restartedRival.calls, 0)
    assert.equal(raw().filter(event => event.type === 'agent.run.completed').length, 0)
    const fields = { operationId: active.operationId, actor: 'cross-process test', reason: 'Observed SDK holder SIGKILL', confirmedStopped: true }
    assert.equal((await ask('reconcile', { ...fields, confirmedStopped: false })).recovery.status, 'insufficient_evidence')
    const recoveries = (await Promise.all([ask('reconcile', fields), ask('reconcile', fields)])).map(reply => reply.recovery)
    assert.deepEqual(recoveries.map(reply => reply.status).sort(), ['already_released', 'released'])
    assert.deepEqual(recoveries[0].audit, recoveries[1].audit)
    const terminals = raw().filter(event => event.type === 'agent.run.completed')
    assert.equal(terminals.length, 1)
    assert.equal(terminals[0].id, active.terminalEventId)
    assert.equal(terminals[0].payload.error.code, 'RUN_ABANDONED')
    const successor = await client(true)
    assert.equal((await successor.request('run')).phase, 'model')
    const successorId = (await ask('state')).state.activeOperation.operationId
    assert.notEqual(successorId, active.operationId)
    assert.equal((await ask('reconcile', fields)).recovery.status, 'already_released')
    assert.equal((await ask('state')).state.activeOperation.operationId, successorId)
    const next = await successor.request('unblock')
    assert.equal(next.calls, 1)
    assert.equal(next.result.status, 'completed')
    assert.ok(next.result.agentRunId)
    assert.notEqual(next.result.agentRunId, active.runId)
    assert.deepEqual((await ask('import')).variables, { included: 'new', untouched: 'stay' })
    const parallelImports = await Promise.all(['left', 'right'].map((contextId, value) => ask('import-shared', { contextId, value })))
    const accepted = parallelImports.find(reply => reply.imported)
    assert.ok(accepted)
    const rejected = parallelImports.find(reply => reply.code === 'SESSION_EVENT_CONFLICT')
    assert.ok(rejected)
    const target = accepted.imported.contextId
    const markers = (await new JsonlEventStore(trace).readByRunId(next.result.agentRunId)).filter(event => event.id === 'shared-preparation')
    assert.deepEqual(markers.map(event => event.payload.value), [target === 'left' ? 0 : 1])
    assert.equal((await ask('state', { contextId: target === 'left' ? 'right' : 'left' })).state.latestCheckpoint, undefined)
    const direct = new Redis({ path: socket, lazyConnect: true, retryStrategy: () => null })
    let ttls
    try {
      await direct.connect()
      ttls = await Promise.all(['included', 'untouched'].map(name => direct.pttl(`context:${contextId}:var:${name}`)))
      assert.equal(ttls[0], -1)
      assert.ok(ttls[1] > 0 && ttls[1] <= 90000, 'out-of-package TTL must survive')
    } finally { direct.disconnect() }
    console.log(JSON.stringify({ sha: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
      redis: execFileSync(binary, ['--version'], { encoding: 'utf8' }).trim(), active, liveRival, restartedRival, recoveries, terminals, ttls, parallelImports,
      explicitRun: { runId: next.result.agentRunId, status: next.result.status, calls: next.calls } }))
  } finally {
    for (const { child } of children) if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL')
    await Promise.allSettled(children.map(({ done }) => done))
    fs.rmSync(dir, { recursive: true, force: true })
  }
}

const run = process.argv[2] === 'worker' ? worker(process.argv[3], process.argv[4], process.argv[5] === 'true') : main(process.argv[2])
run
  .catch(error => { console.error(error); process.exitCode = 1; if (process.connected) process.disconnect() })
