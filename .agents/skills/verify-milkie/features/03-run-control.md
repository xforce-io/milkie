# 执行、停止原因与交付物

## 用户入口

- SDK：`invoke`；AgentConfig.deliverables/onBudgetFinalize；AgentInvokeRequest.control/deliverables
- SDK 执行引擎：包根 `AgentRunExecutor`、兼容名 `AgentRuntime`，以及原 `dist/runtime/AgentRuntime` 模块。
- CLI：`agent run <agentId>`；HTTP：`POST /chat` 的执行结果另见 13

## 源码依据

- [src/runtime/Milkie.ts](../../../../src/runtime/Milkie.ts)
- [src/runtime/AgentRuntime.ts](../../../../src/runtime/AgentRuntime.ts)
- [src/fsm/FSMEngine.ts](../../../../src/fsm/FSMEngine.ts)
- [src/runtime/RunLifecycle.ts](../../../../src/runtime/RunLifecycle.ts)
- [src/runtime/RunControl.ts](../../../../src/runtime/RunControl.ts)
- [src/runtime/deliverables.ts](../../../../src/runtime/deliverables.ts)
- [src/cli/main.ts](../../../../src/cli/main.ts)

## 驾驶路径与判定

| 路径 | 操作 | 可判定结果 |
|---|---|---|
| 单态循环 | 用单个 llm 状态、工具和 WorkingMemory 完成槽位收集，再给出最终文本 | 工具轮继续循环，最终文本结束；不依赖 on/ctx.emit 业务跳转。 |
| 正常 | 确定性模型先调用工具登记产物，再返回最终文本；核对 SDK、CLI 和持久化结束记录 | model_stop 可读；已登记 artifacts 可定位；invoke 的交付清单覆盖 Agent 默认。 |
| 预算/取消 | 分别触发 max_iterations、deadline、AbortSignal；令 finalize 钩子失败 | 停止新增调度；区分 budget_exhausted/deadline/cancelled；钩子失败不改写预算原因。 |
| 不完整/错误 | 缺必选交付物；另让模型连接失败 | 缺必选项标记 partial；runtime_error 与预算耗尽可区分；不自动判定任务成功。 |
| #285 S1.A1 / S1.A2 | 用模型或工具屏障驱动 SDK、低层执行器、共享 SQLite 的两个 CLI 和共享 Redis 的两个 SDK 进程 | 同 context 只准入一次，失败方 `CONTEXT_BUSY` 且不调用模型/工具；不同 context 可以同时执行。Redis 需使用 [14 持久化](14-persistence.md) 的临时服务。 |
| #286 S1.A1 / S1.A2 | 从[英](../../../../docs/en/guide.md#agentrunexecutor)或[中](../../../../docs/zh/guide.md#agentrunexecutor) SDK 参考走到[架构说明](../../../../ARCHITECTURE.md#agent-runtime)，对照上面的源码 | 标准名来自包根；能区分会话准入、Agent Loop、checkpoint 发布，未引入新的并发准入。 |
| #286 S2.A1 | `npm run test:package`：打包、安装，在临时消费者中编译包根和原模块导入并运行产物 | 类型可互用；构造器严格相同，双向 `instanceof` 通过，保留旧反射名称。 |
| #286 S2.A2 | 同一消费者用确定性模型响应从新旧名分别执行成功与失败路径 | 成功输出、checkpoint 事件和错误结果与既有契约一致；无需真实模型或凭据。 |

## 验证方法

包消费者见 [package-distribution.test.ts](../../../../tests/e2e/package-distribution.test.ts)；#286 子项和证据要求见 [L1.8](../../../../docs/design/286-agent-run-executor/product.md#8-验收与效果验证)。

下列命令从仓库根运行；是自动化覆盖入口，不代表上表所有路径已通过。具体执行记录见[首版核验](../references/initial-audit.md)。

```sh
./node_modules/.bin/jest --runInBand --runTestsByPath src/__tests__/stopReason.envelope.test.ts src/__tests__/deliverables.contract.test.ts src/__tests__/runtimeDeadlineCancellation.test.ts src/__tests__/AgentRuntime.control.test.ts src/__tests__/CliAgent.test.ts src/__tests__/FSMEngine.test.ts src/__tests__/RunLifecycle.test.ts tests/e2e/s-011-multi-state-fsm-intent-routing-and-slot-filling.e2e.test.ts
```

- [src/__tests__/stopReason.envelope.test.ts](../../../../src/__tests__/stopReason.envelope.test.ts)
- [src/__tests__/deliverables.contract.test.ts](../../../../src/__tests__/deliverables.contract.test.ts)
- [src/__tests__/runtimeDeadlineCancellation.test.ts](../../../../src/__tests__/runtimeDeadlineCancellation.test.ts)
- [src/__tests__/AgentRuntime.control.test.ts](../../../../src/__tests__/AgentRuntime.control.test.ts)
- [src/__tests__/CliAgent.test.ts](../../../../src/__tests__/CliAgent.test.ts)

## 已知缺口

核心已经移除多态业务 FSM；`fsm.states` 类型残留不代表 `on`/`ctx.emit` 业务拓扑仍可用。s-011 当前测试验证单态工具槽位收集。

checkpointId 仅在事件存储保存快照后返回；子执行和 HTTP 使用共享结果投影。completed 表示执行受控停止，不能独立证明任务完成。修复验收见[本次验收入口](../references/issues-259-261.md)。

## 对应 Stories

- [docs/stories/s-001-react-with-intra-agent-parallel-tools.md](../../../../docs/stories/s-001-react-with-intra-agent-parallel-tools.md)
- [docs/stories/s-009-multi-turn-with-tool-error-recovery.md](../../../../docs/stories/s-009-multi-turn-with-tool-error-recovery.md)

- [s-011 迁移后的确定性验证](../../../../tests/e2e/s-011-multi-state-fsm-intent-routing-and-slot-filling.e2e.test.ts)
