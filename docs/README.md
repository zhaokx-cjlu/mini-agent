# Mini-Agent 教学文档索引

约定：**每完成一批功能，产出三样东西**——完备的中文代码注释、一份重点代码教学文档、一批可直接执行的感受用例（用例写在教学文档里，也在每批交付时单独列出）。

参考教材：本地 `pi` 仓库的 `docs/agent-study/` 六篇源码笔记，以及 `packages/agent` 源码。文档结构沿用它的习惯：设计原理 → 架构位置 → 源码定位 → 关键代码 → 学习深度 → 迁移/自检。

| 批次 | 教学文档 | 验证脚本 | 覆盖能力 |
|---|---|---|---|
| 批次一 | [batch1-stream-events-and-tool-contract.md](batch1-stream-events-and-tool-contract.md) | `examples/verify_batch1.py` | StreamFn 失败编码、事件流、工具契约与钩子、并行三段式（功能 1~6） |
| 批次二 | [batch2-turn-queues-and-context-boundary.md](batch2-turn-queues-and-context-boundary.md) | `examples/verify_batch2.py` | turn/run 双层循环、steering/follow-up、abort、两层消息类型与上下文边界（功能 7、8；含 4/6 回归） |
| 批次三 | [batch3-session-tree-and-branch.md](batch3-session-tree-and-branch.md) | `examples/verify_batch3.py` | 多轮记忆落盘、append-only JSONL 树 + 投影、写盘失败回滚、会话分支与分支摘要（功能 9、10、11） |

## 与原有文档的关系

- `DESIGN.md`：记录的是**原始 demo 的设计**，作为基线保留，不随批次改动。批次一之后循环骨架未变，但工具执行入口从 `execute_tool_safe` 变成了三段式，差异在各批次文档里说明。
- `TODOLIST.md`：学习清单。批次一把 P2 的「权限校验钩子」、P1 的「人工接管」底座提前落地，并给 P1 的 eval 脚本提供了 faux LLM 雏形；批次二给出「多轮对话记忆」的运行期形态，批次三把它落盘成 JSONL 树并支持分支（P1 的多轮记忆至此完成持久化部分，压缩仍是后续批次）。

## 运行约定

```bash
cd /Users/zkx/Desktop/wyb-workspace/mini-agent
.venv/bin/python examples/verify_batch1.py   # 免 API key、免联网，6 个场景
.venv/bin/python examples/verify_batch2.py   # 免 API key、免联网，7 个场景
.venv/bin/python examples/verify_batch3.py   # 免 API key、免联网，7 个场景（临时目录里造真实 JSONL）
.venv/bin/python main.py "你的问题"           # 需 XING_API_KEY（+ 可选 SILICONFLOW_API_KEY / TAVILY_API_KEY）
.venv/bin/python main.py --resume --tree      # 看本地会话树，不需要 key
```
