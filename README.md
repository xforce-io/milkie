# milkie

**A TypeScript library for LLM agents — where every run is a first-class engineering artifact.**

milkie is a TypeScript library for building LLM-powered agents. Its central
commitment: **every agent run — the full reasoning trajectory, not just
the output — is a first-class engineering product**: addressable,
reproducible, forkable, comparable, and attributable.

Under the hood, every agent pattern (dialog, ReAct, multi-state workflows,
multi-agent orchestration) is a finite state machine on one thin runtime.
The runtime, an event-sourced **Agent Trace**, and a deterministic
**Evolution** experiment subsystem together form three peer subsystems.

[中文文档](./README_CN.md) · [Usage Guide](./docs/en/guide.md) · [Architecture](./ARCHITECTURE.md)

---

## Features (implemented today)

- **Agent = FSM** — two state types (`llm` / `action`) compose every agent pattern without special-casing
- **Intra-agent parallelism** — LLM emits multiple `tool_use` blocks in one response; runtime executes them concurrently with `allSettled` join
- **Inter-agent parallelism** — sub-agents declared as named tools; orchestrators spawn them in parallel across independent FSM + context instances
- **Interrupt / Resume** — cooperative yield points save checkpoints; any interrupted run resumes from the exact state
- **Multi-turn conversations** — share a `contextId` across `invoke()` calls to accumulate history
- **Event-sourced Agent Trace** — append-only event log records every LLM / tool I/O with `causedBy` chains; `Milkie.replay(runId)` re-runs a recorded run from the log with zero live LLM calls (byte-identical replay via a non-determinism log)
- **`milkie` CLI** — `agent list / run / resume / interrupt` and `trace inspect / replay` over a `.milkie/agents.json` manifest; SQLite-backed default state store so interrupt / resume work across CLI processes. The CLI is the canonical agent-facing surface (ARCHITECTURE.md invariants 12–13) and every verb maps 1:1 to an SDK call
- **Pluggable backends** — swap state stores (Memory / SQLite / Redis) and trajectory recorders (JSONL / in-memory / console) without touching agent logic
- **Provider-agnostic** — Anthropic and any OpenAI-compatible endpoint out of the box

**Target capabilities** still in development — fork / diff / lineage as
first-class operations over the event log, and the Evolution experiment
subsystem. See [roadmap.md](./roadmap.md) for what's in code today vs. what's
target architecture.

---

## Install

```bash
npm install @freemanxu/milkie@0.1.1
```

Node.js ≥ 20 required.

---

## Quickstart

```typescript
import { Milkie, MemoryStore, TrajectoryStore } from '@freemanxu/milkie'
import type { AgentConfig, ToolDefinition } from '@freemanxu/milkie'

// 1. Define a tool
const webSearch: ToolDefinition = {
  name: 'web_search',
  description: 'Search the web for information.',
  inputSchema: {
    type: 'object',
    properties: { query: { type: 'string' } },
    required: ['query'],
  },
  parallelSafe: true,
  handler: async (input) => {
    const { query } = input as { query: string }
    return { result: `Results for "${query}"` }  // replace with real search
  },
}

// 2. Configure an agent
const researchAgent: AgentConfig = {
  agentId: 'researcher',
  version: '1.0.0',
  systemPrompt: 'You are a research assistant. Use web_search to answer questions accurately.',
  fsm: {
    states: [{ name: 'react', type: 'llm', max_iterations: 10 }],
  },
  model: {
    provider: 'volcengine',       // or 'anthropic'
    model: 'doubao-seed-2.0-lite',
    adapter: 'openai-compatible',
    baseUrl: process.env['VOLCENGINE_API_BASE'],
  },
}

// 3. Run
const milkie = new Milkie({
  stateStore: new MemoryStore(),
  tools: [webSearch],
})
milkie.registerAgent(researchAgent)

const result = await milkie.invoke({
  agentId: 'researcher',
  goal: 'Summarize the key features of TypeScript 5.0',
  input: 'What are the main new features in TypeScript 5.0?',
})

console.log(result.output)
// result.status: 'completed' | 'interrupted' | 'error'
```

---

## CLI

Once the package is installed, the same agent runs from the shell. Drop a
manifest under `.milkie/agents.json` and call the CLI from any directory
inside the project:

```bash
$ cat .milkie/agents.json
{ "agents": [{ "id": "researcher", "file": "../agents/researcher.md" }] }

# 1. List registered agents (auto-loads the manifest on startup)
$ milkie agent list
{"id":"researcher","source":"manifest"}

# 2. Run an agent — records to .milkie/runs/<runId>.jsonl
$ milkie agent run researcher --input "What's new in TypeScript 5.0?"
{"runId":"...","contextId":"...","status":"completed","lastOutput":"..."}

# 3. Replay the recorded run — zero live LLM calls
$ milkie trace replay <runId>
{"newRunId":"...","status":"completed","output":"..."}

# 4. Inspect every event in the run as JSONL
$ milkie trace inspect <runId>
{"id":"...","runId":"...","type":"agent.run.started",...}
{"id":"...","runId":"...","type":"llm.requested",...}
...
```

Available verbs: `agent list / run / resume / interrupt`,
`trace inspect / replay`. See
[CLI surface design](./docs/superpowers/specs/2026-05-24-cli-surface-design.md)
for the full contract and
[agent registration design](./docs/superpowers/specs/2026-05-24-agent-registration-design.md)
for the `.milkie/agents.json` manifest convention.

### Upgrading and recovering persistent sessions

Within one state domain, each `contextId` admits only one run or import at a time. `milkie agent state <contextId>` shows the active operation separately from the published checkpoint. Use `agent interrupt <contextId> --run-id <id>` to target a run (also pass `--operation-id` for a reusable SDK run ID). Interrupts do not queue while idle.

Before upgrading an existing SQLite/JSONL domain, **stop every legacy writer and back up state, variables, and events**. Run `milkie agent migrate-sessions --data-dir <existing-dir>` before reopening the domain. Use the existing project `.milkie` directory or the directory configured for `serve`. With Redis or a custom state store providing atomic session commits, a trusted host calls `migrateSessions({ confirmedStopped: true })` while all writers are stopped. When the event store cannot enumerate history, the host must verify it offline before setting `opaqueTraceVerified: true`. Legacy event interfaces still support normal runs and history, but not imports. Never mix old and new writers or run the old version directly after new writes.

Neither restart nor timeout clears an abandoned operation. After confirming that execution stopped and checking external effects, a trusted host can use `milkie agent reconcile <contextId> --data-dir <existing-dir> --operation-id <id> --reason <evidence> --confirmed-stopped`, or SDK `reconcileSession`. Retrying the same operation returns its audit; releasing it does not start another run. Durable Redis requires one writable primary and logical DB, AOF with `appendfsync always` (including during rewrites), and `noeviction`. Do not roll back the state domain or automatically promote an asynchronous replica. Shared history requires a shared event domain; JSONL sharing requires reliable SQLite file locking on the same host.

---

## Core Concept: Agent = FSM

Every agent is described by a list of **states**. There are only two state types:

| Type | Behavior |
|------|----------|
| `llm` | Calls the LLM in a loop. Exits when a tool emits an FSM event, or on plain text output (`DONE`). |
| `action` | Runs a deterministic handler (e.g. spawn a sub-agent). No LLM call. |

States declare transitions in an `on` map:

```typescript
fsm: {
  states: [
    {
      name: 'classify',
      type: 'llm',
      tools: ['classify_intent'],   // tool emits INTENT_ORDER or ESCALATE
      on: {
        INTENT_ORDER: 'collect_slots',
        ESCALATE:     'escalated',
      },
    },
    {
      name: 'collect_slots',
      type: 'llm',
      tools: ['collect_slot'],      // tool emits SLOTS_COMPLETE when all filled
      on: { SLOTS_COMPLETE: 'confirm' },
    },
    {
      name:     'escalated',
      type:     'llm',
      terminal: true,               // no exit — produces final message
    },
  ],
}
```

A tool triggers a transition by calling `ctx.emit()` in its handler:

```typescript
handler: async (input, ctx) => {
  const { intent } = input as { intent: string }
  ctx.emit(intent === 'order' ? 'INTENT_ORDER' : 'ESCALATE')
  return { intent }
}
```

See the [Usage Guide](./docs/en/guide.md) for multi-agent orchestration, interrupt/resume, and the full API reference.

---

## Architecture

milkie is structured as three peer subsystems:

- **Agent Runtime** — execution engine that puts LLM-driven autonomy inside FSM structure
- **Agent Trace** — preserves every agent run as a first-class object; supports inspection, replay, fork, diff, and lineage as deterministic projections over the event log
- **Evolution** — deterministic experiment subsystem for iterating agent configurations

The full target architecture, cross-cutting invariants, and an
[Implementation Status](./ARCHITECTURE.md#implementation-status) section
calibrating current code vs. target are documented in
[ARCHITECTURE.md](./ARCHITECTURE.md).

User-facing scenarios are tracked under [docs/stories/](./docs/stories/) with
their own [README](./docs/stories/README.md) and
[INDEX](./docs/stories/INDEX.md).

---

## Examples

Runnable demos live under [examples/](./examples/) — see its
[README](./examples/README.md) for the full index. In short:

- [`s-005-replay`](./examples/s-005-replay/) — deterministic replay over
  a frozen fixture: record with an in-process stub gateway, replay via
  SDK and CLI, identical output, zero live LLM calls. No API key.
- [`s-002-inspect`](./examples/s-002-inspect/) — render a recorded run as
  a self-contained HTML `trace report`. No API key.
- [`agent-docs-qa`](./examples/agent-docs-qa/) — a real 三国演义 Q&A agent
  with live trace observation and skill loading in a local web UI.
  Requires an API key.

---

## License

MIT

### 外部 CLI 执行

统一执行、查询、取消与原生会话续接的 SDK 用法见[外部执行 SDK](docs/agent-cli-execution.md)。提供 Grok/Pi 适配，默认只读；支持范围与真实验收入口见文档。

### 来源观测保留清理

通过 `ExecutionClient.purgeObservations(runId)` 或 Sidecar `observation.purge`，可以幂等清理已结束且原生停止、无待核对工具的 Run 观测缓冲。能力以 `observation.purge=true` 声明；SDK/协议仍为版本 1 的增量扩展。读取清理中或已清理来源分别返回 `cleanup_pending` / `expired`，不伪造完整或业务成功。该操作保留执行/工具记录、原生功能会话与认证材料；活动或停止未确认时拒绝，不执行取消。详见 [#278 v0.3](docs/design/278-harness-observation-tool-callbacks.md)。


Codex原生搜索候选（[#283](https://github.com/xforce-io/milkie/issues/283)）：`ExecutionClient.start(contextId, input, { webSearch: "live", timeoutMs: 180000 })`可显式选择`disabled`/`cached`/`live`，默认禁用；只有Codex支持启用，恢复同Context须使用首次模式。`client.webSearches(runId)`或Sidecar `web_search.read({runId})`读取原生返回的查询、动作及可得results。null不是已取得结果，complete仅表示成功执行的记录生命周期已完整；没有返回来源时不能从作者文本补造。其它原生能力保持关闭，原生搜索计量与宿主工具计量分开；目前不承诺请求前搜索次数限制。真实联网及Inquiry消费尚待验证，不能据确定性/原生本机夹具称已解阻。契约见[设计v0.1](docs/design/283-codex-native-web-search.md)。
