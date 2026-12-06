# 存储、重启与发布物

## 用户入口

- SDK：MemoryStore、SQLiteStore、RedisStore；MemoryEventStore、JsonlEventStore；MemoryTraceObjectStore、FileTraceObjectStore；TrajectoryStore/recorders
- CLI：serve --state-store sqlite --data-dir；包 @freemanxu/milkie 的 milkie binary

## 源码依据

- [src/store/MemoryStore.ts](../../../../src/store/MemoryStore.ts)
- [src/store/SQLiteStore.ts](../../../../src/store/SQLiteStore.ts)
- [src/store/RedisStore.ts](../../../../src/store/RedisStore.ts)
- [src/trace/JsonlEventStore.ts](../../../../src/trace/JsonlEventStore.ts)
- [src/trace/TraceObjectStore.ts](../../../../src/trace/TraceObjectStore.ts)
- [src/trajectory/TrajectoryStore.ts](../../../../src/trajectory/TrajectoryStore.ts)
- [src/cli/serve.ts](../../../../src/cli/serve.ts)
- [package.json](../../../../package.json)

## 驾驶路径与判定

| 路径 | 操作 | 可判定结果 |
|---|---|---|
| 本地持久化 | 在临时目录建立 SQLite+JSONL 存储，执行并保存状态；关闭后用同目录重建实例 | 历史、变量和 context 路由仍可读取；Memory 配置仅保证当前进程。 |
| 环境错误 | 缺少 sqlite data-dir、SQLite ABI 不匹配、缺失对象文件 | 错误明确，不能静默降级到内存并声称已持久化。 |
| 发布物 | 构建并本地 pack，在新临时消费者目录安装包，运行 milkie --help 和 agent list | 包包含 dist/cli/index.js 和可执行入口；无需消费者构建源码；不得误装无 scope 的 milkie。 |
| Redis | 启动明确的测试 Redis，执行跨连接存取、TTL 和会话恢复 | 状态可共享且隔离；未启动 Redis 时标未验证，不把 Memory 结果外推。 |
| #285 S4.A1 | 真实 SQLite/Redis 中保持一进程运行，另一进程重开；杀死持有者再重开，Redis 同时从原目录重启 AOF | 活实例和失联实例都不被自动接管，未追加伪终态，未进入新模型或工具。 |
| #285 S4.A2 | 确认原进程已停且核对外部作用，用 CLI/SDK 按 operationId 解除；并发、重试、错误标识和缺证据分别运行 | 只有一次解除和一个终态；同一审计可查；旧标识不影响新 run；解除后须显式启动。取消未收敛的 handler 时仍持有占用。 |

## 验证方法

下列命令从仓库根运行；是自动化覆盖入口，不代表上表所有路径已通过。具体执行记录见[首版核验](../references/initial-audit.md)。

```sh
./node_modules/.bin/jest --runInBand --runTestsByPath src/__tests__/MemoryStore.test.ts src/__tests__/SQLiteStoreContextVars.test.ts src/__tests__/SQLiteStore.abiMismatch.test.ts src/__tests__/serve-persistence.test.ts src/__tests__/MemoryEventStore.test.ts src/__tests__/assertUnpublished.test.ts
```

- [src/__tests__/MemoryStore.test.ts](../../../../src/__tests__/MemoryStore.test.ts)
- [src/__tests__/SQLiteStoreContextVars.test.ts](../../../../src/__tests__/SQLiteStoreContextVars.test.ts)
- [src/__tests__/SQLiteStore.abiMismatch.test.ts](../../../../src/__tests__/SQLiteStore.abiMismatch.test.ts)
- [src/__tests__/serve-persistence.test.ts](../../../../src/__tests__/serve-persistence.test.ts)
- [src/__tests__/MemoryEventStore.test.ts](../../../../src/__tests__/MemoryEventStore.test.ts)
- [src/__tests__/assertUnpublished.test.ts](../../../../src/__tests__/assertUnpublished.test.ts)
- 构建后运行 `node tests/e2e/session-redis.cjs /path/to/redis-server`，见 [Redis 双进程探针](../../../../tests/e2e/session-redis.cjs)。它只使用私有 socket 和临时持久 AOF 目录，不连接默认 Redis。

## 已知缺口

真实 Redis 与消费者安装首版未执行；npm pack/prepack 会构建，安装可能访问 registry，按本次验证范围执行。新 checkpointId 可在 JSONL 重建后精确恢复，无需 stateStore UUID 索引；历史裸 UUID 不新增全局扫描支持。
