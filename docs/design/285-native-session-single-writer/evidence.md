# #285 设计依据

状态为 **产品基线已批准**，设计索引版本 **285-v0.3**。关联 [Issue #285](https://github.com/xforce-io/milkie/issues/285)。

| 设计 | 判定 | 文档与版本 | 依据 |
|---|---|---|---|
| L1 | reuse | [产品设计 L1 v0.1](product.md) · [离线交互](ontology.html) | 沿用既有产品决策和十条必需验收。 |
| L2 | write | [技术设计 L2 v0.3](technical.md) | 根据同线程只读审计闭合快照兼容、原子写入、入口、终态、迁移和环境契约。 |
| 产品确认 | 已批准 | L1 v0.1 / L2 v0.3 / 285-v0.3 | 见下方确认记录；不代表候选人工审查或独立验收通过。 |

## 产品确认

在 [#285 Amp 会话](https://ampcode.com/threads/T-01a2492e-0924-73a2-8eb4-33049e2cc196) 的实施授权消息中，用户确认：在提示「请回复『批准 #285』」之后，实际回复原话为「approve」，适用于 L1 v0.1 / L2 v0.3（索引 285-v0.3）。批准仅覆盖该基线及 [L2 §9](technical.md#9-风险与评审点) 所列两项兼容边界，不代替候选代码的人工或独立审查。

## 基线问题证据

- **版本与环境**：`70c5289f9d2c4e9ddd0db466e0ed1b32d1b6dc5e`。基线当前分支中复跑 Node 24.21.0、MemoryStore、MemoryEventStore 及假模型。探针经公开 `Milkie.invoke/getContextState/interrupt` 和真实内存存储接口，无供应商调用。原始输出保存在本地忽略目录 `test-output/verify-milkie/issue-285-how/reproduction.log`。
- **预期和观察**：按 Issue S1、S2，同一会话主线应只有一次活动执行，查询应区分活动 run 和快照。探针用模型屏障让两个请求同读旧值，工具观测为 `[0, 1, 1]`，两个 run 记录相同的前驱，latest 只有一个。两者仍在执行时，查询返回此前的 `completed`。先对空闲会话中断再启动，目标 run 返回 `interrupted`。内存 CAS 的两个并发请求都成功。
- **机制依据**：[Milkie](../../../src/runtime/Milkie.ts#L410) 在启动前读取未占用的会话指针，[AgentRuntime](../../../src/runtime/AgentRuntime.ts#L1092) 追加快照后无条件更新最新指针，[MemoryStore](../../../src/store/MemoryStore.ts#L28) 在 CAS 读写之间让出执行。SSE 目前按 context 订阅，[CLI](../../../src/cli/main.ts#L174) 在恢复前另行读取指针。这些是源码核对，这一轮内存 SDK 探针不涉及 HTTP 或 SQLite/Redis，HTTP 另见下项。
- **HTTP 基线补证**：同一基线 SHA 下，用确定性模型从真实 loopback `POST /chat` 发两次同会话请求。请求 A 的 SSE 收到 A 和 B 两条 `agent.run.started`，请求 B 只收到 B 的 started，两条终态分别仍对应各自输出。原始输出在本地忽略目录 `test-output/amp-285-286/285-sse-baseline.log`。这是 S2.A2 的修复前对照。
- **兼容依据**：[精确恢复 #259](../259-checkpoint-resume.md) 和 [恢复边界 #260](../260-resume-lifecycle.md) 维持快照 ID、新 run、旧事件及精确来源。[悬空运行 #205](../205-orphan-run-reconciliation.md) 与 [Issue 讨论](https://github.com/xforce-io/milkie/issues/205) 说明启动扫描的历史目的和旧部署假设。现状扫描没有跨实例停止证据。提交 `a0b1fe6`、`cc10a29` 说明事件是快照事实源，latest 指针派生当前会话前驱链。本票继续沿用这两个职责。
- **Portable Session v1 兼容探针**：Amp Space 从相同基线重新编译，用 Node 22.23.5 驱动真实 SDK。普通 v1 往返保留历史和变量。根 run 的 A 已发布、B 仅追加时，旧读端会从主事件列表选 B，即使附加精确 A 引用；主列表以 A 为最后一个 checkpoint 后，旧读端可恢复 A，较早的精确 ID 仍可读。同一字段扩展在旧读端重导出时不会保留。原始 Trace 未被改写，新版自动导出、扩展往返和并发幂等仍属候选验收。原始输出与探针在 `test-output/amp-285-286/portable-v1-baseline/`。
- **S4.A1 双进程基线**：Amp Space 使用 Node 22.23.5、真实 SQLite 3.49.2 和 JSONL，经两个独立进程的 `buildServeStores` 打开同一临时数据域。A 在假网关屏障仍可响应 IPC 时，B 启动后为 A 追加 `interrupted / RUN_ABANDONED`。放行 A 后同一 run 再追加 `completed / model_stop`，形成双终态。数据和逐阶段 JSONL 位于 `test-output/amp-285-286/s4a1-live-startup-baseline/run.YzZ35S/`。这是 S4.A1 的修复前证据。
- **SQLite 提交边界探针**：在显式事务里同时修改模拟最新指针和会话变量。提交前 SIGKILL，重开保留两项旧值；提交后 SIGKILL，两项新值都可读。日志位于 `test-output/amp-285-286/285-sqlite-import-transaction-probe.log`。这是后端可行性证据，未执行 Milkie 候选导入。
- **验证范围**：仅完成基线问题确认和设计文档检查。跨进程后端、候选 HTTP 隔离、停止核对、兼容迁移和真正的修复验收尚未运行。后续证据分别记录基线、候选和后端环境。

## 验证环境

- **Node / SQLite**：默认 Node v24.21.0 复用当前 SQLite 扩展失败（扩展 ABI 127、运行时 137）。只调整该次命令的 Node 入口，使用 `~/.npm/_npx/52027bd8fc0022aa/node_modules/node/bin/node`（v22.23.5、ABI 127）成功打开 `better-sqlite3` 内存数据库并查询 `sqlite_version()`，结果为 `3.49.2`。这不是跨进程 SQLite 验收。
- **Redis**：此前只在默认 PATH 和默认端口探测，不代表本机不可验收。本次交付监督已校验并编译官方 Redis 7.2.17，记录文件 `test-output/amp-285-286/redis-bin.txt` 指向 `/tmp/milkie-redis-285.Ywy5Df/redis-7.2.17/src`。本轮从该目录实际执行 `redis-server --version` 与 `redis-cli --version`，均为 7.2.17；监督线程已从独立 Unix socket 实跑 `PING` 得到 `PONG`。未把版本与 smoke 记成候选并发或持久性验收。
- **Redis 基线探针**：本次使用独立 Redis 7.2.17 和真实 `RedisStore`，以两组独立 Node 进程验证现有 CAS。缺键时两者均返回 `false`，同一已有值竞争时恰有一个成功。开启 AOF 且正常关闭、重启后仍能读取胜者值。日志位于 `test-output/amp-285-286/285-redis-baseline.log`。这证明现有 CAS 无法承担首次占用，并证明环境可驱动；候选原子占用和进程强杀后的恢复验收待实现后执行。
- **候选隔离**：用该二进制起独立临时 Redis，禁用 TCP 监听，专用 Unix socket、临时数据目录，按 L2 §6 设置持久性。两个 SDK 子进程只显式连接该 socket；退出时仅停止本次启动的进程与清理本次数据。禁止连接用户 Redis 或对其执行清库；既有默认端口脚本不作为本票的候选验证命令。

## Issue 到设计的对应

| Issue Story | L1.8 验收 | L2 |
|---|---|---|
| S1 | S1.A1、S1.A2 | §3 启动，§4 原子占用，§8 S1 |
| S2 | S2.A1、S2.A2 | §3 低层及子执行，§5 查询、中断与 SSE，§8 S2 |
| S3 | S3.A1、S3.A2 | §3 单次选取、发布与条件导入，§4 v1 兼容视图及按 run 幂等，§8 S3 |
| S4 | S4.A1、S4.A2 | §5 宿主数据域，§6 停止、恢复审计与 #205，§8 S4 |
| S5 | S5.A1、S5.A2 | §4 存储兼容，§6 Redis 持久条件，§7 升级与回退，§8 S5 |

## 审阅版本摘要

v0.2 统一了架构图中的 Runtime 边界和引擎命名。v0.3 闭合审计发现的技术边界；获批后同步状态和已确认的兼容边界，不变更产品规则或验收。摘要由当前工作区文件计算；索引不对自身作自引用摘要。评审变更设计时同次更新版本、摘要与受影响的验收映射。
- `product.md` · SHA-256 `ca80b26b4d9d32495a71eff476d3f2ab66fd8ee6bb6456eaf4cd13c91558c6dc`
- `technical.md` · SHA-256 `d11ae69dd205aabe8d2a80b2bd602789498af27c30c190f0f137772b0e868fad`
- `ontology.html` · SHA-256 `4d3cb1674de1e2f27b1502dba085bd6855f3e6a8886a280b4bb67b88075eb057`
