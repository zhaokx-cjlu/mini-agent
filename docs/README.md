# Mini-Agent 教学文档索引

约定：**每完成一批功能，产出三样东西**——完备的中文代码注释、一份重点代码教学文档、一批可直接执行的感受用例（用例写在教学文档里，也在每批交付时单独列出）。

参考教材：本地 `pi` 仓库的 `docs/agent-study/` 六篇源码笔记，以及 `packages/agent` 源码。文档结构沿用它的习惯：设计原理 → 架构位置 → 源码定位 → 关键代码 → 学习深度 → 迁移/自检。

| 批次 | 教学文档 | 验证脚本 | 覆盖能力 |
|---|---|---|---|
| 批次一 | [batch1-stream-events-and-tool-contract.md](batch1-stream-events-and-tool-contract.md) | `examples/verify_batch1.py` | StreamFn 失败编码、事件流、工具契约与钩子、并行三段式 |

## 与原有文档的关系

- `DESIGN.md`：记录的是**原始 demo 的设计**，作为基线保留，不随批次改动。批次一之后循环骨架未变，但工具执行入口从 `execute_tool_safe` 变成了三段式，差异在各批次文档里说明。
- `TODOLIST.md`：学习清单。批次一相当于把 P2 的「权限校验钩子」、P1 的「人工接管」底座提前落地，并给 P1 的 eval 脚本提供了 faux LLM 雏形。

## 运行约定

```bash
cd /Users/zkx/Desktop/wyb-workspace/mini_agent
.venv/bin/python examples/verify_batch1.py   # 免 API key、免联网
.venv/bin/python main.py "你的问题"           # 需 XING_API_KEY（+ 可选 SILICONFLOW_API_KEY / TAVILY_API_KEY）
```
