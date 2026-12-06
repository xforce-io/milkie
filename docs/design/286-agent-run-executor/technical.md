# #286 执行引擎兼容 · L2 v1 · Draft

## 1. 设计依据与技术目标

[Issue #286](https://github.com/xforce-io/milkie/issues/286) · [L1 v1](product.md) S1.A1–S2.A2。只变更公开命名和该名称的发现路径。

## 2. 现状与范围

`src/index.ts` 从 `src/runtime/AgentRuntime.ts` 导出类；`package.json` 指向 CommonJS `dist/index.js` 和 `dist/index.d.ts`，并打包 `dist/`。`Milkie.invoke` 查找 Agent、准备会话并恢复上次 checkpoint；`resume` 和 `replay` 同样创建执行器。`AgentRuntime.run` 驱动循环；`persistCheckpoint` 追加事件并更新会话索引。

## 3. 总体架构与关键路径

同一实现模块导出构造器别名，包根重导出两名。`Milkie` 的构造调用采用标准名，子 Agent 仍使用原类的本地绑定。不移动文件、不新建包装或中转模块。

## 4. 数据与状态契约

构造器、原型和私有成员的类型来源仍只有一个。checkpoint 形态、发布顺序、会话索引不变。

## 5. 接口与协作契约

根入口和已有 `dist/runtime/AgentRuntime` 都具备值和类型别名。旧模块类型（包括 `AgentRuntimeOptions`）不变；不新增选项类型或模块路径，错误映射不变。

## 6. 运行与保障机制

保留 `class AgentRuntime` 声明及诊断栈中的类名；不重写 `name` 属性。`AgentFactory` 到执行器的引用仍为仅类型引用，无新增运行时模块依赖。

## 7. 迁移、发布与回滚

旧应用无需修改，无数据迁移；后续可自行换用标准导入名。撤回仅需回退该增量导出和对应文档。

## 8. 测试与验证

S1/S2 主要功能文件为 [03-run-control](../../../.agents/skills/verify-milkie/features/03-run-control.md)。S1.A1/A2 走 SDK 文档与架构，再对照源码；S2.A1/A2 走现有包分发测试，从真实 tarball 安装并编译、运行消费者。仓库 `npm test` 覆盖既有执行与回放回归；功能地图检查覆盖入口和链接结构，不代替消费验证。

## 9. 技术风险与开放问题

避免用子类/包装造成身份分裂、仅导出 JS 值造成声明退化，或移动实现导致旧模块、栈和依赖边界变化。栈保留类名和模块，不承诺精确源码行号。
