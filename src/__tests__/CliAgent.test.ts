import { main } from '../cli/main'
import type { MainResult } from '../cli/main'
import { SQLiteStore } from '../store/SQLiteStore'
import fs from 'fs'
import path from 'path'
import os from 'os'
import { spawnSync } from 'child_process'

describe('CLI: agent list', () => {
  let tmpDir: string

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'milkie-cli-'))
    fs.mkdirSync(path.join(tmpDir, '.milkie'))
    fs.mkdirSync(path.join(tmpDir, 'agents'))
  })

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true })
  })

  function writeAgentFile(name: string, agentId: string): void {
    const content = `---
agentId: ${agentId}
fsm:
  states: []
model:
  provider: stub
  model: stub
  adapter: stub
---
test`
    fs.writeFileSync(path.join(tmpDir, 'agents', name), content)
  }

  function writeManifest(agents: { id: string, file: string }[]): void {
    fs.writeFileSync(
      path.join(tmpDir, '.milkie', 'agents.json'),
      JSON.stringify({ agents }),
    )
  }

  it('outputs JSONL for each agent loaded from manifest', async () => {
    writeAgentFile('router.md',   'router')
    writeAgentFile('verifier.md', 'verifier')
    writeManifest([
      { id: 'router',   file: '../agents/router.md' },
      { id: 'verifier', file: '../agents/verifier.md' },
    ])

    const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
    try {
      const result = await main(['agent', 'list'])
      expect(result.exitCode).toBe(0)

      const lines = result.stdout.trim().split('\n').filter(Boolean)
      expect(lines).toHaveLength(2)
      const ids = lines.map((l: string) => (JSON.parse(l) as { id: string }).id).sort()
      expect(ids).toEqual(['router', 'verifier'])
    } finally {
      cwdSpy.mockRestore()
    }
  })

  it('--help prints usage and exits 0', async () => {
    const result = await main(['--help'])
    expect(result.exitCode).toBe(0)
    expect(result.stdout).toMatch(/Usage: milkie/)
    expect(result.stdout).toMatch(/agent/)
  })

  it('unknown command exits non-zero with diagnostic on stderr', async () => {
    const result = await main(['bogus'])
    expect(result.exitCode).not.toBe(0)
    expect(result.stderr).toMatch(/bogus|unknown/i)
  })

  it('outputs nothing and exits 0 when no manifest is found upward from cwd', async () => {
    const isolatedDir = fs.mkdtempSync(path.join(tmpDir, 'isolated-'))
    const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(isolatedDir)
    try {
      const result = await main(['agent', 'list'])
      expect(result.exitCode).toBe(0)
      expect(result.stdout).toBe('')
    } finally {
      cwdSpy.mockRestore()
    }
  })

  describe('run / resume / interrupt (need .milkie/ + state)', () => {
    beforeEach(() => { jest.replaceProperty(process, 'env', { ...process.env, OPENAI_API_KEY: 'fixture' }) })
    afterEach(() => { jest.restoreAllMocks() })

    function writeAgentFile(name: string, agentId: string): void {
      const content = `---
agentId: ${agentId}
fsm:
  states: []
model:
  provider: stub
  model: stub
  adapter: openai-compatible
---
sys`
      fs.writeFileSync(path.join(tmpDir, 'agents', name), content)
    }

    function writeManifest(agents: { id: string, file: string }[]): void {
      fs.writeFileSync(
        path.join(tmpDir, '.milkie', 'agents.json'),
        JSON.stringify({ agents }),
      )
    }
    function writeTerminalErrorAgentFile(name: string, agentId: string): void {
      const content = `---
agentId: ${agentId}
fsm:
  states:
    - name: act
      type: action
      handler: missing_tool
model:
  provider: stub
  model: stub
  adapter: openai-compatible
---
sys`
      fs.writeFileSync(path.join(tmpDir, 'agents', name), content)
    }

    async function seedResumableCheckpoint(contextId: string, runId: string): Promise<void> {
      const stateStore = new SQLiteStore({ path: path.join(tmpDir, '.milkie', 'state.sqlite') })
      await stateStore.init()
      await stateStore.set(`context:${contextId}:checkpoint-run:latest`, runId)
      stateStore.close()

      const checkpoint = {
        checkpointId: 'checkpoint-terminal-error',
        sequence:     1,
        goal:         'resume error',
        currentTurn:  'resume error',
        fsm:          { currentState: 'paused', resumeState: 'react', stateData: null },
        context: {
          workingMemory: { data: {}, log: [] },
          regions:       { epoch: 0, regions: [] },
        },
        pendingEvents: [],
        children:      [],
        meta: {
          agentId:    'router',
          agentRunId: runId,
          timestamp:  1,
          traceId:    'trace-terminal-error',
        },
      }
      fs.mkdirSync(path.join(tmpDir, '.milkie', 'runs'), { recursive: true })
      fs.writeFileSync(
        path.join(tmpDir, '.milkie', 'runs', `${runId}.jsonl`),
        [JSON.stringify({
          id: 'legacy-start', runId, type: 'agent.run.started', actor: 'router', timestamp: 0,
          payload: { agentId: 'router', goal: 'resume error', input: 'fixture', contextId },
        }), JSON.stringify({
          id:        'checkpoint-event',
          runId,
          type:      'agent.checkpoint',
          actor:     'router',
          timestamp: 1,
          payload:   { checkpoint },
        })].join('\n') + '\n',
      )
    }

    function expectTerminalAgentError(result: MainResult, runId: string, contextId: string): void {
      expect(result.exitCode).toBe(1)
      expect(JSON.parse(result.stdout.trim())).toMatchObject({
        runId,
        contextId,
        status: 'error',
      })
      expect(JSON.parse(result.stderr.trim())).toMatchObject({
        error: {
          code:    'AGENT_RUN_ERROR',
          status:  'error',
          runId,
          contextId,
        },
      })
    }

    it('agent run emits terminal error JSON to stdout and AGENT_RUN_ERROR to stderr', async () => {
      writeTerminalErrorAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])

      const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
      try {
        const result = await main(['agent', 'run', 'router', '--input', 'fail'])
        const { runId, contextId } = JSON.parse(result.stdout.trim()) as { runId: string, contextId: string }
        expectTerminalAgentError(result, runId, contextId)
      } finally {
        cwdSpy.mockRestore()
      }
    })

    it('CLI entry process exits 1 for a terminal agent error', () => {
      writeTerminalErrorAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])

      const childEnv = { ...process.env }
      delete childEnv.LOG_LEVEL

      const child = spawnSync(
        process.execPath,
        [
          '--import',
          path.join(__dirname, '..', '..', 'node_modules', 'tsx', 'dist', 'loader.mjs'),
          path.join(__dirname, '..', 'cli', 'index.ts'),
          'agent',
          'run',
          'router',
          '--input',
          'fail',
        ],
        { cwd: tmpDir, encoding: 'utf8', env: childEnv },
      )

      expect(child.status).toBe(1)
      expect(JSON.parse(child.stdout.trim()).status).toBe('error')
      expect(JSON.parse(child.stderr.trim()).error.code).toBe('AGENT_RUN_ERROR')
    })

    it('agent resume emits terminal error JSON to stdout and AGENT_RUN_ERROR to stderr', async () => {
      const contextId = 'ctx-terminal-error'
      const runId = 'run-terminal-error'
      writeTerminalErrorAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])
      await seedResumableCheckpoint(contextId, runId)

      const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
      try {
        const blocked = await main(['agent', 'resume', contextId])
        expect(JSON.parse(blocked.stderr).error.code).toBe('SESSION_MIGRATION_REQUIRED')
        const migrated = await main(['agent', 'migrate-sessions', '--data-dir', path.join(tmpDir, '.milkie')])
        expect(JSON.parse(migrated.stdout)).toEqual({ migrated: true })
        const result = await main(['agent', 'resume', contextId])
        const resumedRunId = (JSON.parse(result.stdout.trim()) as { runId: string }).runId
        expect(resumedRunId).not.toBe(runId)
        expectTerminalAgentError(result, resumedRunId, contextId)
        const events = fs.readFileSync(path.join(tmpDir, '.milkie', 'runs', `${resumedRunId}.jsonl`), 'utf8')
          .trim().split('\n').map(line => JSON.parse(line))
        expect(events.find(e => e.type === 'agent.run.started').payload).toMatchObject({ previousRunId: runId })
        expect(events.filter(e => e.type === 'agent.run.completed')).toHaveLength(1)
      } finally {
        cwdSpy.mockRestore()
      }
    })


    it('agent run exits non-zero when the agentId is not in the manifest', async () => {
      writeAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])

      const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
      try {
        const result = await main(['agent', 'run', 'unknown-agent', '--input', 'hi'])
        expect(result.exitCode).not.toBe(0)
        expect(result.stderr).toMatch(/unknown-agent|Agent not found/i)
      } finally {
        cwdSpy.mockRestore()
      }
    })

    it('agent interrupt on an idle context returns no-active-run and writes no state', async () => {
      writeAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])

      const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
      try {
        const result = await main(['agent', 'interrupt', 'ctx-abc'])
        expect(result.exitCode).toBe(0)
        expect(JSON.parse(result.stdout.trim())).toEqual({
          contextId: 'ctx-abc',
          status:    'no-active-run',
        })
        expect(fs.existsSync(path.join(tmpDir, '.milkie', 'state.sqlite'))).toBe(false)
      } finally {
        cwdSpy.mockRestore()
      }
    })

    it('agent resume exits non-zero when no checkpoint exists for the contextId', async () => {
      writeAgentFile('router.md', 'router')
      writeManifest([{ id: 'router', file: '../agents/router.md' }])

      const cwdSpy = jest.spyOn(process, 'cwd').mockReturnValue(tmpDir)
      try {
        const result = await main(['agent', 'resume', 'no-such-context'])
        expect(result.exitCode).not.toBe(0)
        expect(result.stderr).toMatch(/no checkpoint|no-such-context/i)
      } finally {
        cwdSpy.mockRestore()
      }
    })
  })
})
