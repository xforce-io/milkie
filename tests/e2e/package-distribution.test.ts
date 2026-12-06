import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

type PackedFile = { path: string }
type PackResult = { filename: string; files: PackedFile[] }

const ROOT = path.resolve(__dirname, '../..')

function run(command: string, args: string[], cwd: string): string {
  return execFileSync(command, args, {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, npm_config_audit: 'false', npm_config_fund: 'false' },
  })
}

describe('npm package distribution', () => {
  let tempRoot: string

  beforeEach(() => {
    tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'milkie-package-'))
  })

  afterEach(() => {
    fs.rmSync(tempRoot, { recursive: true, force: true })
    fs.rmSync(path.join(ROOT, 'dist'), { recursive: true, force: true })
  })

  it('installs an npm pack tarball with a runnable CLI and both executor names', () => {
    fs.rmSync(path.join(ROOT, 'dist'), { recursive: true, force: true })
    const manifest = JSON.parse(
      fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'),
    ) as { name: string; version: string }
    expect(manifest).toMatchObject({
      name: '@freemanxu/milkie',
      version: '0.1.1',
    })


    const packJson = run('npm', ['pack', '--json', '--pack-destination', tempRoot], ROOT)
    const packed = (JSON.parse(packJson) as PackResult[])[0]
    if (!packed) throw new Error('npm pack did not produce a tarball')
    const paths = packed.files.map(file => file.path)

    expect(paths).toEqual(expect.arrayContaining([
      'dist/index.js',
      'dist/index.d.ts',
      'dist/runtime/AgentRuntime.js',
      'dist/runtime/AgentRuntime.d.ts',
      'dist/cli/index.js',
      'agents/diagnoser.md',
    ]))

    const consumer = path.join(tempRoot, 'consumer')
    fs.mkdirSync(path.join(consumer, '.milkie'), { recursive: true })
    fs.mkdirSync(path.join(consumer, 'agents'), { recursive: true })
    fs.writeFileSync(path.join(consumer, 'package.json'), '{"private":true}\n')
    fs.writeFileSync(
      path.join(consumer, '.milkie', 'agents.json'),
      '{"agents":[{"id":"dataspace","file":"../agents/dataspace.md"}]}\n',
    )
    fs.writeFileSync(
      path.join(consumer, 'agents', 'dataspace.md'),
      '---\nagentId: dataspace\nfsm:\n  states: []\nmodel:\n  provider: stub\n  model: stub\n  adapter: stub\n---\nconsumer test\n',
    )

    run('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', path.join(tempRoot, packed.filename)], consumer)

    const binary = path.join(consumer, 'node_modules', '.bin', 'milkie')
    expect(run(binary, ['--help'], consumer)).toContain('Usage: milkie')
    expect(run(binary, ['agent', 'list'], consumer)).toContain('"id":"dataspace"')

    fs.writeFileSync(path.join(consumer, 'executor.ts'), `
import assert from 'node:assert/strict'
import {
  AgentRunExecutor, AgentRuntime, DefaultIOPort, InMemoryRecorder,
  MemoryEventStore, MemoryStore, ModelGatewayError,
} from '@freemanxu/milkie'
import {
  AgentRunExecutor as ModuleExecutor, AgentRuntime as ModuleRuntime,
  type AgentRuntimeOptions,
} from '@freemanxu/milkie/dist/runtime/AgentRuntime'

async function main() {
  assert.equal(AgentRunExecutor, AgentRuntime)
  assert.equal(AgentRuntime, ModuleRuntime)
  assert.equal(AgentRunExecutor, ModuleExecutor)
  assert.equal(AgentRuntime.name, 'AgentRuntime')

  const failure = {
    code: 'MODEL_AUTH_ERROR', message: 'Fixture rejected the request',
    phase: 'request', provider: 'fixture', model: 'fixture', retryable: false,
  } as const

  for (const [entry, Executor] of [
    ['root standard', AgentRunExecutor], ['root legacy', AgentRuntime],
    ['original module', ModuleRuntime],
  ] as const) {
    for (const fail of [false, true]) {
      const eventStore = new MemoryEventStore()
      const options: AgentRuntimeOptions = {
        config: {
          agentId: 'fixture', version: '1.0.0', systemPrompt: 'A deterministic fixture',
          fsm: { states: [{ name: 'react', type: 'llm' }] },
          model: { provider: 'fixture', model: 'fixture', adapter: 'fixture' },
        },
        goal: 'Run the fixture', input: 'fixed input', contextId: 'fixture-context',
        agentRunId: entry + (fail ? '-error' : '-success'),
        eventStore, stateStore: new MemoryStore(), recorder: new InMemoryRecorder(),
        ioPort: new DefaultIOPort({
          async complete() {
            if (fail) throw new ModelGatewayError(failure)
            return {
              content: [{ type: 'text', text: 'fixture finished' }],
              toolCalls: [], finishReason: 'end_turn',
            }
          },
          async *stream() { throw new Error('Unexpected streaming call') },
        }),
      }
      const deep: ModuleRuntime = new Executor(options)
      const legacy: AgentRuntime = deep
      const standard: AgentRunExecutor = legacy
      const roundTrip: ModuleRuntime = standard
      assert.ok(roundTrip instanceof AgentRuntime)
      assert.ok(roundTrip instanceof AgentRunExecutor)
      assert.ok(roundTrip instanceof ModuleRuntime)

      const result = await roundTrip.run(options.input)
      const { agentRunId, contextId, status, stopReason, output, error, checkpointId } = result
      assert.equal(agentRunId, options.agentRunId)
      assert.equal(contextId, options.contextId)
      if (fail) {
        assert.equal(status, 'error')
        assert.equal(stopReason, 'runtime_error')
        assert.equal(output, failure.message)
        assert.deepEqual(error, failure)
      } else {
        assert.equal(status, 'completed')
        assert.equal(stopReason, 'model_stop')
        assert.equal(output, 'fixture finished')
        assert.ok(checkpointId)
        const checkpoints = (await eventStore.readByRunId(agentRunId))
          .filter(event => event.type === 'agent.checkpoint')
        assert.equal(checkpoints.length, 1)
        assert.equal((checkpoints[0].payload as { checkpoint: { checkpointId: string } })
          .checkpoint.checkpointId, checkpointId)
      }
      console.log(JSON.stringify({ entry, agentRunId, contextId, status, stopReason, output, error, checkpointId }))
    }
  }
}

void main().catch(error => { console.error(error); process.exitCode = 1 })
`)

    execFileSync(process.execPath, [path.join(ROOT, 'node_modules/typescript/bin/tsc'),
      '--strict', '--target', 'ES2022', '--module', 'Node16', '--esModuleInterop',
      '--skipLibCheck', '--types', 'node', '--typeRoots', path.join(ROOT, 'node_modules/@types'),
      'executor.ts',
    ], { cwd: consumer, stdio: 'inherit' })
    console.info(run(process.execPath, ['executor.js'], consumer).trim())
  })
})
