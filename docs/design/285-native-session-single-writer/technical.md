# #285 Milkie 会话协调技术设计

状态为 **产品基线已批准**，版本 **L2 v0.3**。对应 [Issue #285](https://github.com/xforce-io/milkie/issues/285)、[L1 v0.1](product.md)、[批准记录](evidence.md#产品确认)。

## 1. 设计依据与技术目标

以已确认的 L1 v0.1 的 R1–R7 和 S1.A1–S5.A2 为基线。本版闭合技术契约，不改变产品规则和验收。Milkie 会话的占用、活动状态、最新 checkpoint 指针和恢复审计共用一个一致性域。保留现有模型与工具执行、事件格式、精确恢复、CLI 和 HTTP 正常协议。模型推理、外部 Harness 与任务编排不在本次变更范围。

## 2. 现状与改动范围

[基线复现](evidence.md#基线问题证据)通过公开 Milkie SDK 观察到两个同会话 run 从同一 checkpoint 启动、活动状态仍取旧终态、空闲中断命中新 run，以及 MemoryStore 双 CAS 成功。

| 边界 | 已有机制与改动责任 |
|---|---|
| [Milkie](../../../src/runtime/Milkie.ts) | `invoke/resume` 装配一次执行；查询、导出、历史和导入不再各自解释旧指针，统一读取会话协调的权威引用。所有发布点使用同一协调端口，其权威状态在共享后端，不在进程内。 |
| [AgentRuntime](../../../src/runtime/AgentRuntime.ts) / [AgentFactory](../../../src/runtime/AgentFactory.ts) | 继续生成 checkpoint、运行循环和消费中断。公开 `run/continueTurn/executeFSM/interrupt` 与子执行均遵守当次占用边界。 |
| [CLI](../../../src/cli/main.ts) / [HTTP](../../../src/cli/serve.ts) | 当前 CLI 先读 latest 取 agent/goal，再让 SDK 解析 latest 别名。改为占用后只选一次。原生 HTTP SSE 从按 context 广播改为按本请求获准的 run 订阅。 |
| [EventStore](../../../src/trace/EventStore.ts) / [JsonlEventStore](../../../src/trace/JsonlEventStore.ts) | 继续拥有原始快照事件和 Trace。#205 的启动扫描目前无法分辨另一活实例。托管的新记录由占用判定与恢复入口协调，旧记录保留在停机切换后的遗留处理路径。 |

## 3. 总体架构与关键路径

```mermaid
flowchart LR
    E[现有 SDK CLI HTTP] --> M
    O[受信宿主恢复入口] --> C
    subgraph NR[Milkie 原生 Runtime]
        M[Milkie 入口]
        C[会话协调]
        A["单次执行引擎 · AgentRuntime"]
        M -->|确认准入后启动| A
        M -->|准入 查询 中断 导入| C
        A -->|请求发布或消费中断| C
    end
    C --> S[现有状态后端的原子操作]
    A --> T[IOPort 模型与工具]
    A --> J[事件存储 快照与 Trace]
```

**命名和对象。** Agent 配置定义执行行为。Milkie 会话以 `contextId` 标识，跨多次 run 延续状态。run 以 `runId` 标识，记录一次执行。checkpoint 标识可恢复的快照。会话协调负责运行准入、活动身份与快照发布，单次执行引擎负责运行 Agent Loop。外框使用「Milkie 原生 Runtime」，引擎框保留实现类名 `AgentRuntime`。本票保留既有公开导出。后续如需统一内部代码命名，建议用 `AgentRunExecutor`，并保留旧名对同一构造器的兼容导出。

OpenAI Agents SDK 用 `Runner` 执行 Agent Loop，并把跨 run 的历史放在 `Session`。LangGraph 按 thread 持久化 checkpoint，LangSmith Agent Server 另定义同一 thread 同时接到新请求时的处理策略。 [OpenAI Runner](https://openai.github.io/openai-agents-python/ref/run/) · [OpenAI Sessions](https://openai.github.io/openai-agents-python/sessions/) · [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [LangSmith 并发策略](https://docs.langchain.com/langsmith/double-texting)

协调实现是原生 Runtime 内部模块，随库部署。状态后端实现原子条件更新。独立会话无全局运行锁，SQLite 的提交短事务可以串行，模型和工具执行在事务外并行。

**启动。** 普通执行或 latest 恢复按已知 `contextId` 原子取得占用及当时的权威快照引用，然后只解析该引用一次。该对象同时决定恢复内容、`previousRunId` 和 CLI 恢复所需的 agent/goal；CLI 保留空输入默认值，HTTP 保留服务指定的 agent、`continue` goal 和既有输入默认值。适配器不预读、不把别名交给第二次解析；SDK 的旧 context 别名进入同一路径。精确历史恢复先读指定的不可变快照以识别 context，再取得占用；发布所比较的是准入时的权威引用，不是历史恢复源。保留缺失 `meta.contextId` 的旧精确快照创建新 context 的行为；已知 context 的 latest 路径不因旧快照缺该字段而换 context。活动身份必须先于 `started`、模型和工具；校验失败且尚无运行副作用时仅释放本次占用，不造 Trace run。

**发布与结束。** 运行时先追加 `agent.checkpoint` 并确认目标 ID 可读；支持 crash-safe 的后端还须 `confirmRunDurable`，才可按持有者和预期引用提交该精确指针。提交前不得将该快照用于 latest、Portable Session 的恢复位置或成功返回值。托管 Trace 在准入时为本次 `operationId` 登记不可复用的 started/terminal 事件 ID，最终只按本次执行对账；正常结束、错误和协作式中断都须在执行停止、终态已确认后才释放。原始快照与会话指针不是跨库事务，故障见 §6。

**导入。** 校验包的结构和引用后，原子取得目标会话占用；已占用返回 `CONTEXT_BUSY`，空闲但 `expectedLatestRunId` 不符返回条件冲突。按 §4 准备和确认事件后，在同一状态事务提交精确引用和包内变量；提交仍校验持有者、准入时引用及调用方条件。导入中途失败可留下可按 ID 读取的准备事件，不更新 latest，也不部分写变量。条件仅比较公开的 runId，不是同一 run 内两次快照间的 CAS；内部另比较完整引用。`getSessionHistory` 从已发布 run 沿 `previousRunId` 读历史，`exportSession` 按已发布精确引用构造包；两者不以待提交导入或正在追加的 checkpoint 改选根。

**兼容入口。** 公开 `AgentRuntime.run/continueTurn/executeFSM` 均在改动实例的 turn/FSM 状态或调用任何效果前进入同一准入边界。外部直接调用 `executeFSM` 保留原返回和执行范围，内部循环使用已准入的私有执行路径，不二次占用；`continueTurn` 仅在准入后更新 turn。构造签名和低层 `runId` 可复用，每次操作另有唯一 `operationId`。实例 `interrupt()` 保持同步签名，只给本实例当前操作发本地信号，空闲无操作；信号不跨 `operationId` 保留。调用者自行维护的低层 Trace 不由 Milkie 猜测归属；其普通事件仍遵守事件后端的写入串行规则。Replay 用隔离状态和回放 I/O，跳过实时占用、中断和发布；`complete`、普通变量/投影接口及外部 Harness/Sidecar 不改协议。

子执行先以独立 context 取得占用，再写父子活动关联及子 `started`，直到子 Trace 终态、子本地执行及其受控调用收敛才释放，不能在 `AgentRuntime.run` 返回时提前释放供外层补终态。活动关联记录父、子的 `operationId`；父中断只按该身份传播，登记子关系和检查父中断须无漏窗：已发出的中断阻止尚未登记的子效果，已登记的子可被精确通知。`AgentFactory` 仍负责调用注入的执行器；Milkie 的 spawn 路径不可绕过上述准入。

## 4. 数据与状态契约

| 信息 | 唯一事实源与约束 |
|---|---|
| 会话元数据 | 按 `contextId` 的版本化状态记录。包含最新快照引用、可选的占用和状态修订号。占用包含唯一 `operationId`、操作类型、可选 `runId`、执行者身份、时间信息及目标绑定的中断标记。占用与指针变更经同一个原子域。 |
| 快照引用 | 新发布引用 `{runId, checkpointId}`。旧 runId 索引按停写时的旧规则选一次；缺快照 ID 时固定到所选 checkpoint 的事件 ID，只有旧 blob 时引用原状态键。所有引用都禁止遇错回退到同 run 的最后一个事件。 |
| 快照内容及执行记录 | 现有 IEventStore 的原始事件。保持事件格式，`previousRunId` 与 `resumedFromCheckpointId` 继续标识恢复来源。历史恢复使用的源快照独立于取得占用时观察到的 latest。 |
| 活动与恢复状态 | 占用状态包括运行/导入中、已请求中断、状态未知及核对中。它可以与已完成 checkpoint 同时存在。完成对账后清除占用。恢复操作有按 `operationId` 索引的持久审计结果，不随最近快照更新丢失。 |

原子操作契约包括：空键独占创建并返回当时的快照引用；按 `operationId` 比较并更新中断、心跳和释放；按持有者与预期引用发布；按原占用登记恢复，原子写入完成审计并释放。心跳和中断不改变发布比较的快照引用；成功发布后，同一持有者以新引用为下次预期值。会话记录和最近提交身份一起更新；需重试的恢复结论单独持久保留。状态一致性域相同是共享会话的前置，独立存储之间不会隐式协调。

`IStateStore` 的基础 KV 签名保留。新增会话原子能力，内置后端直接提供，自定义后端通过同一事务域提供；不以 get/set 模拟。Memory 在无 `await` 的临界区完成比较和写入，并修正基础 CAS 竞态；SQLite 使用短 `BEGIN IMMEDIATE` 写事务和唯一键；Redis 采用单主实例的 Lua，先校验并准备全部写入，再以一条 `SET` 或 `MSET` 提交。Portable Session v1 只传变量值：包内键覆盖且清除旧 TTL，包外键连同 TTL 不动。新旧普通变量 API 的 TTL 语义不变；导入不传递 TTL，也不在 `MSET` 后另设 TTL。外部 ExecutionStore 保留原协议。

**Portable Session v1 兼容视图。** 保留 `schemaVersion: 1`、`latestRunId`、`events` 和 `variables`。精确可表达时，新增可选 `manifest.latestCheckpointId`，与根 run 组成发布引用。`events` 按原有 run-tree 收集，保留原事件 ID、内容、因果引用及顺序，但不包含根 run 中排在已发布快照之后的 checkpoint 事件。将这些移出的 checkpoint 原样放在可选 `rootCheckpointTail`（各项带其在未投影 `events` 中的原始位置）；其余事件，即使发生在 A 之后，也不裁剪。附加字段不改变源库 raw Trace；新版导入验证投影和附加字段的根 run、位置、事件类型、唯一 ID 及内容，再还原事件准备顺序。空目的库保持该顺序；已有 Trace 只追加缺失事件，不重排。快照没有 ID 的旧根仍用同一旧版可见视图，由新版导入把该事件 ID 固定为引用。

| 路径 | A 已发布、同根 run 的 B 只追加时 |
|---|---|
| v0.3 规则导出 → 新版导入 | `events` 中 A 是根 run 的最后一个 checkpoint；引用 A，B 在附加历史。A/B 原样保存，B 可按精确 ID 查看，latest 只恢复 A。 |
| v0.3 规则导出 → 原版 v1 导入 | 原版忽略附加字段，从 `events` 按根 run 选到 A；不会导入或晋升 B。此保证针对包的恢复视图，不授权同一在线状态域混用新旧写入者。 |
| 原版 v1 包 → 新版导入 | 没有精确引用时，只从包内 `events` 按旧规则选最后一个根 checkpoint，并固定该选择；不从目的库重新选。若旧包已经同时携带 A/B，则只能解释为旧格式所表达的 B；该包没有 A 才是已发布位置的证据。精确引用存在却与兼容视图不符则拒绝，不降级猜测。 |

**按 run 幂等追加。** 事件后端以其自身的 `(runId, eventId)` 和 run 写入边界为准，不能靠目标 context 的占用代替。导入按包内顺序使用该边界：同 ID 同 JSON 内容（忽略对象键顺序）为 no-op，同 ID 不同内容为冲突；缺失事件追加、不复制既有事件。恢复终态还在同一边界检查本次 started/terminal 的身份，正常终态与 `RUN_ABANDONED` 不能为一个操作各写一份。重试如命中已存在事件，也须确认所需耐久性，不能把 no-op 当成已 fsync。`BroadcastingEventStore` 转发内部能力；不广播已存在的事件，且导入或补写不向活请求注入实时进度。

MemoryEventStore 在同步临界区提供该能力。托管 JSONL 在同一事件目录下为每个 run 使用独立的 SQLite 旁库写事务作为跨进程互斥，复用既有 SQLite 依赖；所有托管追加（含普通追加、导入和补终态）在同一 run 锁内完成检查和文件写入，不持锁执行模型或工具。进程退出由 SQLite 回收锁；旁库不保存 Trace 真相，不得在线删锁库。仅支持可靠 SQLite 文件锁的同主机共享目录；自定义跨主机事件后端须在自己的事务域提供等价能力。完整 JSONL 记录不改写；崩溃留下的未换行尾部不能作为事件读取，仅允许在锁内截除经确认未提交的残尾并重试；中间损坏必须报错。仅实现旧 `IEventStore` 的后端保留常规运行/历史和状态侧解除；Portable Session 导入需幂等追加能力，缺失时在写事件前返回 `SESSION_EVENT_STORE_UNSUPPORTED`，不模拟原子性。原始终态的能力边界见 §6。

## 5. 接口与协作契约

| 入口 | 契约 |
|---|---|
| SDK 执行 | 保留 `invoke/resume` 签名和成功结果。启动前冲突抛出 `code: CONTEXT_BUSY`，可携带当前活动目标。未启动请求不产生伪 run。缺失 checkpoint 保持 `CHECKPOINT_NOT_FOUND`。配置缺失的原子能力在写入前返回 `SESSION_STORE_UNSUPPORTED`，只读历史仍可使用既有事件路径。 |
| SDK 查询与中断 | `getContextState` 同读一个会话记录的活动身份和发布引用，增量返回 `activeOperation` 和 `latestCheckpoint`；`exists/paused/resumable/currentState` 仍投影快照，`interruptSignaled` 只投影当次活动执行的中断标记。保留 `interrupt(contextId): Promise<void>`，空闲时不写入。`interruptRun(contextId, runId, options?)` 返回 `signaled` 或 `no_active_run`；对于可重用的低层 ID，缺少 `options.operationId` 返回 `INTERRUPT_TARGET_INCOMPLETE`，标识不匹配不影响当前执行。仅按 context 的请求在同一次原子操作中选择并更新当前活动执行，不中断导入，不为未来运行排队。 |
| CLI | 保留 `agent run/resume/interrupt` 的正常输出及退出约定。新增 `agent state <contextId>`；中断接受可选 `--run-id` 和随附的 `--operation-id`，无 runId 时走返回结果的 context 中断路径。成功保留 `interrupt-signaled`，无目标返回 `no-active-run`。占用冲突保留失败退出方式及错误 JSON 外壳，输出 `CONTEXT_BUSY`，不降成 `CLI_ERROR`。 |
| HTTP | `/chat`、`/resume` 保持 SSE 200、已有白名单、token 与终端字段。只在本请求获准后建立按唯一 runId 的订阅，随后才允许写首个 `started`；保留已有 context 订阅供非原生消费者用。拒绝流只发自身 `error` 与一个 `agent.run.completed`，增量带冲突码，不携带未获准 runId。先登记响应关闭处理；准入完成时若已关闭，不建订阅、不写帧，获准的运行仍继续；准入后断开只退订。`/interrupt` 可带 `runId`、随附的 `operationId`，无 runId 时也返回真实受理结果，无目标为 `signaled:false`。导入成功保留 `conditionApplied`，忙和条件冲突以不同结构化错误码返回 409。 |
| 宿主恢复 | 受信 SDK `reconcileSession` 在调用方打开的状态和事件域运行；SQLite 管理 CLI 为 `milkie agent reconcile <contextId> --data-dir <path> --operation-id <id> --reason <reason> --confirmed-stopped`。`--data-dir` 指向既有 `state.sqlite`/`runs` 域，与 serve 的同名参数或旧 CLI 实际使用的 `.milkie` 路径一致；不向上搜索、不载入 Agent manifest、不创建不存在的域。请求结果为已解除、重复解除、占用不匹配或依据不足。由部署权限约束，审计主体来自受信宿主身份；普通 HTTP 不开放解除。 |

## 6. 运行与保障机制

- **活动判定。** 活动写入默认每 10 秒更新心跳，30 秒未见更新可展示未知。该时间只影响查询与诊断，既不设置占用 TTL，也不允许自动取得占用。时钟偏差、暂停、网络分区和进程消失采用相同的保守判定。原执行重新证明仍持有占用时可恢复可观测状态。
- **停止与副作用。** 在实际 handler 入口登记未收敛的本地调用，包括 action、普通/并行工具和子执行；跟踪实际 handler promise，不以可提前取消的 I/O 包装结果为准。关闭新效果入口、本地调用收敛、终态确认后才正常释放；暂不能证明时保留占用并展示未知，不把 API 返回或 `AbortSignal` 当作停止证明。自定义 I/O 延迟执行回调时也要在 handler 入口重新检查当次操作；远端已接收的请求和外部业务效果由宿主独立核对。
- **存储故障。** 快照已追加但尚未发布时仍可按精确 ID 读取，latest 不变。准入、发布、提交导入或释放应答丢失时，读回占用、引用及对应提交身份来确认；无法确认则返回 `SESSION_STATE_UNKNOWN`，不启动或调度新效果，不盲重试，不替换占用。权威状态暂不可读时查询报错，不投影为无活动；指针已提交而终态未确认时仍保留该快照和占用。后续写入、迟到发布或释放都必须比较持有者，不能依靠进程本地状态。
- **Redis 持久部署。** 写者使用同一逻辑 DB 和唯一可写主实例。持久恢复承诺要求 AOF、`appendfsync always`、重写期间不放宽 fsync、`maxmemory-policy noeviction`；占用、迁移标记和恢复审计不得设置 TTL。禁止在域上执行清库、回退、异步副本自动提升或让第二主实例接收写入；不可证明数据未回退时须停写并核对，不使用恢复出来的空记录自动接管。多个实例续接历史还须访问同一可读的事件域。无持久 Redis 的单写验证不代表失联后占用仍在。
- **恢复与 #205。** 普通 serve/CLI/SDK 启动均不扫描并补写终态。受信解除先核对预期占用和停止证据，原子登记一次审计请求（含固定补写内容和时间）；未完成的重复请求复用原记录，已完成的重复请求直接返回既有结论，不触碰新占用。按本次 started/terminal 事件 ID，而非仅 runId，检查是否需要补 `RUN_ABANDONED`；沿用 `interrupted`、`phase: recovery`、`retryable: true`。保存并确认既有正常终态或幂等补写耐久后，原子提交完成审计并释放原占用；失败则保持核对中，重试继续。无 started、无事件存储，或自定义事件存储未声明幂等终态能力时，仅完成状态与审计并据此投影恢复结论，不伪造原始 Trace。旧记录只在 §7 停写迁移时处理；启动另一个实例并不提供原执行已停止的证据。
- **审计。** 持久记录 `contextId`、`operationId`、关联 `runId`、宿主身份、核对理由与结果。审计不记录工具原始输入或凭证。持久存储不可写时返回错误，无事件存储不影响状态存储的审计。

## 7. 迁移、发布与回滚

1. **停写与预检。** 对同一状态域及共享事件域停止旧 SDK、CLI、HTTP 和其他会写入该域的进程，确认执行已停止，备份状态库、会话变量和事件目录。旧程序不会识别新版本门禁，禁止并行靠部署隔离保证。SQLite 使用 `milkie agent migrate-sessions --data-dir <path>` 显式打开既有域，路径和权限规则同 §5；Redis/自定义后端由持有同一状态和事件域的受信 SDK 管理入口运行。
2. **准备、迁入与提交。** 先以域级版本标记进入可重入的迁移准备态，新写者在同一原子准入中检查此标记。迁移枚举旧 `context:<id>:checkpoint-run:latest` **与** `context:<id>:checkpoint:latest`，包含只有 blob 无 run 指针的会话。按原有「run 事件优先、旧 blob 后备」选定并固定引用；保留原键、v1/v2 内容和旧 ID（包括裸 UUID 的状态键兼容及旧 run 格式；未知精确 ID 不扫描、不退回 latest）。旧空闲中断键不迁入。仅在此停写阶段对遗留的顶层 started 无终态执行 #205，沿用 §4 按 run 检查及幂等持久化；不处理归属不明、损坏或疑似仍活动的记录，报出待核对项并停止切换。核对完再发布新版本标记；处理中途退出可续迁，不能半切换。确认没有旧会话状态、旧中断键及遗留 Trace 的空域才可直接初始化；没有 run 指针不是空域证据。切换后新权威记录缺失不能靠旧指针自动补成可写状态。
3. **回退。** 迁移成功、业务尚未写入前可从备份回退。已有新写入后停止写入并优先前向修复。若确需旧程序，只能由离线迁移核对并显式重建旧 runId 指针，且确认它与旧读取规则选择的快照相同；无法无损映射时不得直接运行旧版本。回退证据应列明保留或舍弃的数据，经授权后再操作。

## 8. 测试与验证

| L1 验收 | 层级、入口和证明边界 | 功能文件 |
|---|---|---|
| S1.A1–A2 | 空键原子占用；用屏障证明 Memory 同进程和低层公开入口只执行一次且不同 context 可重叠；SQLite 用两个真实 CLI 进程，Redis 用两个 SDK 进程共享真实后端。断言拒绝方模型/工具调用为零，假模型只替换推理。 | [03 执行控制](../../../.agents/skills/verify-milkie/features/03-run-control.md) |
| S2.A1–A2 | SDK/CLI/HTTP 持有活动执行时真实中断，再验证空闲与旧目标对下一 run 零影响；补同一低层 runId 重用和父子传播。对真实 HTTP 双流逐帧断言拒绝流无他方事件、只有一个终态；分别在准入前等待和首帧后断连，确保无残留订阅且不取消健康执行。 | [04 中断恢复](../../../.agents/skills/verify-milkie/features/04-interrupt-resume.md) |
| S3.A1–A2 | SDK 精确历史恢复、未知 ID 与回放；CLI/HTTP latest 竞争时用不同 agent/goal 或快照标记证明未混读。SDK/HTTP 条件导入、旧持有者迟到、同 run 幂等/冲突的跨进程 Trace 写入、A/B 三条 Portable 路径、失败后 latest 与变量不变、成功后包内/包外 TTL 兼容。旧消费者路径用原版 v1 代码验证。 | [09 会话移植](../../../.agents/skills/verify-milkie/features/09-session-portability.md) |
| S4.A1–A2 | 真实子进程分别保持活实例和中途终止：用同数据域重启检查不误补终态、不自动接管；通过受信 CLI/SDK 核对阻断、审计、并发解除及重试、终态已存在/写后未确认、显式新启动。用延迟工具证明取消和本地收敛不同；用有数据的持久 Redis 验证进程重启后占用仍在。 | [14 持久化](../../../.agents/skills/verify-milkie/features/14-persistence.md) |
| S5.A1–A2 | 旧版 SQLite/JSONL/Portable Session fixture 演练 blob-only、旧 runId 索引、旧精确 ID、迁移中断及旧空闲中断键。复用 SDK/CLI/HTTP 成功契约；验证无事件存储、自定义后端能力缺失、禁混写及显式数据目录。 | [13 HTTP 服务](../../../.agents/skills/verify-milkie/features/13-http-service.md) |

实施时在列出的功能文件补齐新入口和驾驶方法。Redis 候选验证使用独立临时实例、专用 Unix socket 和临时持久目录，禁止复用或清理用户 Redis；环境证据见 [设计依据](evidence.md#验证环境)。记录候选 SHA、真实入口和后端版本；环境 smoke、基线现象和候选验收分别记录，设计阶段不标 S1–S5 通过。

## 9. 风险与评审点

- **已确认的产品边界：** SSE 和空闲中断兼容（旧 `interrupt(): Promise<void>` 的无结果兼容，新入口提供可判定反馈）、同域停写迁移、失联解除仅限受信宿主及其审计。产品批准不代表候选通过验证或审查。
- **旧消费者的兼容上限：** 原版 v1 可恢复已发布位置 A，但原版重导出不保留自己不理解的附加历史。新版保留原库 raw Trace、全部打包引用和历史 ID，不晋升仅追加的 B。旧包若已丢失发布信息，无法反推。
- **旧自定义事件后端的导入边界：** 常规运行、查询及状态侧解除保留；安全导入需要 §4 原子能力。后端不具备该能力时明确拒绝，不伪造去重或允许半提交。
