# 批次三：会话持久化、JSONL 树与分支（功能 9、10、11）

依据：`session_store.py`、`agent.py`（`AgentSession`）、`main.py`，对照 pi `packages/coding-agent/src/core/session-manager.ts`、`docs/session-format.md` 与 `pi/docs/agent-study/05-session-persistence.md`。行号会漂移，下面用「文件 → 函数/类」定位。

**本批范围**：9（多轮对话记忆的持久化形态）、10（append-only JSONL + `id`/`parentId` + 叶子指针 + 投影 + 写盘失败回滚）、11（`branch()` 只挪指针、回到某轮重试）。批次二里 `session.messages` 跨 run 保留只是**运行期**记忆，进程一关就没了；本批把它落盘并做成树。

一句话概括：**历史不可变，状态靠投影；分支只是挪一个指针。**

---

## 1. 设计原理

### 1.1 两个问题

**A. 进程崩了、关了，对话要能恢复。** 模型消息、工具结果、系统提示都得落盘。最便宜的方案是 append-only 日志：每行一个 JSON，崩溃最多丢最后一行。

**B. 用户想回到第 5 轮重新问。** 如果会话是一个数组，"回去重试"意味着要么覆盖后面的历史（丢掉旧分支），要么复制一份新文件（文件数爆炸）。

**解法**（和前端 event sourcing / Redux 的时间旅行同源）：

- 每条 entry 有 `id` 和 `parentId`，追加时父节点是"当前叶子"；文件只追加，从不改写已写的行。
- 分支 = 把叶子指针挪到某个旧节点，之后追加的 entry 自然成为它的另一个子节点，旧分支原地保留。
- 发给模型的上下文不是存的那个数组，而是**从叶子往根走一遍再投影**出来的。

```
[system] ── [user "改成 8080"] ── [assistant] ─┬─ [user "继续"]        ← 叶子 A
                                                └─ [user "改成 9090"]    ← 叶子 B
```

切到叶子 B 时，`build_path()` 从 B 走到根，A 的后续完全不可见，但也没被删除。压缩、编辑重试、分支都不需要"修改"历史，只是追加一条 entry 改变投影——下一批的压缩正是这么做。

### 1.2 为什么要"写盘失败回滚内存"

`_append_entry` 是内存先改、再写盘。如果写盘失败却把内存留着，这条没进文件的 entry 会成为下一条 entry 的父节点，文件里就出现指向缺失父节点的悬空链接，`open()` 时整份会话读不回来。所以 catch 里那三行（pop / del by_id / 恢复 leaf）是**正确性代码**，不是防御性装饰。

### 1.3 为什么落盘挂在事件订阅者上

批次一引入事件流时说「日志/UI/持久化都是订阅者」，本批兑现：`AgentSession._persistence_subscriber` 只做一件事——收到 `message_end` 就把 `data.message` 写成一条 entry。循环、工具、队列完全不知道磁盘存在；将来换数据库或远程存储，换这个订阅者即可（pi 的 `AgentSession._handleAgentEvent` 同款）。

---

## 2. 架构位置与文件格式

```
main.py --resume / --session / --branch / --tree
  └─ agent.AgentSession(session_manager=...)
       ├─ _append_message()  →  message_end 事件  →  _persistence_subscriber
       │                                              └─ session_store.SessionManager.append_message
       ├─ run() 开始：无历史时 build_projection() 恢复（功能 9）
       └─ branch() / branch_with_summary()：挪指针 + 用投影刷新 messages（功能 11）

session_store.SessionManager
  ├─ 内存：entries[] + by_id + leaf_id
  ├─ 磁盘：sessions/<ts>_<id>.jsonl（每行一个 JSON，只追加）
  └─ 投影：build_path() → build_projection() → convert_to_llm → chat
```

文件示例（首行 header，之后每行 entry）：

```json
{"type":"session","version":1,"id":"...","timestamp":"...","cwd":"..."}
{"type":"message","id":"a1b2c3d4","parentId":null,"timestamp":"...",
 "message":{"role":"system","content":"..."}}
{"type":"message","id":"b2c3d4e5","parentId":"a1b2c3d4","timestamp":"...",
 "message":{"role":"user","content":"..."}}
{"type":"branch_summary","id":"c3d4e5f6","parentId":"a1b2c3d4","fromId":"b2c3d4e5","summary":"..."}
```

`sessions/` 已加入 `.gitignore`（本地会话数据不入库）。

---

## 3. 重点代码定位表

| 文件 → 定位 | 看什么 | pi 对应 |
|---|---|---|
| `session_store.py` → `_append_entry` | ★ 内存先改、`_persist` 写盘、失败三行回滚 | `session-manager.ts:1222` `_appendEntry` |
| `session_store.py` → `_persist` | 首次 `"x"` 连 header 一起写，之后 `"a"` 追加一行 | `:1202` `_persist` |
| `session_store.py` → `build_path` | ★ 10 行树遍历：叶子 → 根 → reverse | `:390` `buildSessionPath` |
| `session_store.py` → `build_projection` | ★ entry → 应用消息；branch_summary 转 `role=summary` | `:439` `sessionEntryToContextMessages`、`:546` `buildSessionProjection` |
| `session_store.py` → `branch` | ★ 分支就一行：`self.leaf_id = entry_id` | `:1629` `branch` |
| `session_store.py` → `open` / `continue_recent` / `create` / `in_memory` | 恢复 by_id 与叶子；空会话不建文件 | `SessionManager` 静态构造 |
| `agent.py` → `_persistence_subscriber` | ★ 订阅 message_end 落盘；事件流设计的收益 | `agent-session.ts:1267` |
| `agent.py` → `_append_message` / `_append_message_sync` | 统一消息入口，避免某个分支漏了持久化 | — |
| `agent.py` → `run` 开头的 `build_projection()` | ★ 功能 9：重启后从投影恢复历史 | `buildSessionContext()` |
| `agent.py` → `branch` / `branch_with_summary` | ★ 功能 11：挪指针 + 刷新内部历史 | `branchWithSummary` (`:1650`) |
| `main.py` | `--resume` / `--session` / `--branch` / `--tree` 体验入口 | `/resume`、`/tree` |

---

## 4. 关键代码讲评

### 4.1 追加与回滚（`session_store.py`）

```python
entry = self._new_entry(entry_type, payload)   # parentId = 当前叶子
previous_leaf = self.leaf_id
self.entries.append(entry); self.by_id[entry["id"]] = entry; self.leaf_id = entry["id"]
try:
    self._persist(entry)
except Exception:
    self.entries.pop(); self.by_id.pop(entry["id"], None); self.leaf_id = previous_leaf
    raise
```

注意 `_persist` 第一次用 `"x"` 打开（文件已存在则失败），把 header 和第一条 entry 一次性写入；空会话不建文件。这是 pi 的做法，避免留下一堆空会话文件。

### 4.2 投影就是一次走指针（`session_store.py` → `build_path`）

```python
path = []
current = self.by_id.get(self.leaf_id)
while current:
    path.append(current)
    parent = current.get("parentId")
    current = self.by_id.get(parent) if parent else None
path.reverse()
return path
```

存储是树，上下文是路径的投影。`build_projection()` 再把 entry 翻译成应用消息：`message` 原样，`branch_summary` 变成 `{"role": "summary", ...}`，经批次二的 `convert_to_llm` 变成一条带固定前后缀的 user 文本。模型不知道发生过分支，只看到「之前的历史总结如下」——**这是三批功能串起来的地方**。

### 4.3 分支只挪指针（`agent.py` → `branch`）

```python
self.session_manager.branch(entry_id)          # 就一行：leaf_id = entry_id
self.messages = self.session_manager.build_projection()   # 用新路径刷新运行期历史
```

文件一行没动，旧分支 entry 全在。下一次 `run()` 追加的 user 消息，其 `parentId` 就是 `entry_id`，自然成为第二个子节点。`branch_with_summary` 多追加一条 `branch_summary` entry，让新分支的模型知道被放弃的分支探索过什么。

### 4.4 持久化是订阅者，不是循环里的一行（`agent.py`）

```python
def _persistence_subscriber(self, event):
    if event.type == "message_end" and event.get("message") is not None:
        self.session_manager.append_message(event.get("message"))
```

所有消息（system / user / assistant / tool）都经 `_append_message` 发 `message_end`，订阅者串行执行，写盘完成后循环才继续——这正是批次一 `EventBus.emit` 串行 await 的屏障语义。`inject()` 是同步 API，走 `_append_message_sync` 直接落盘，文档上单独标注了这个例外。

---

## 5. 与 pi 的对照：刻意简化了什么

| pi 有，本批没做 | 原因 |
|---|---|
| `model_change` / `thinking_level_change` / `custom` / `usage` / `label` / `context_edit` 等 entry | 只做会话主干；`context_edit` 是"追加 entry 改投影"的高级形态，理解投影后随时可加 |
| 叶子指针持久化（`leaf` entry）、v1→v3 迁移 | 恢复时默认文件最后一条 entry 为叶子，分支切换不跨进程保留 |
| `forkFrom` / `createBranchedSession`（把一条路径拷成新文件） | 树已经能在同一文件里分支，不需要复制 |
| 会话列表并发扫描、只读接口、分支 UI | 产品层需求 |
| 压缩 entry（`compaction` + `firstKeptEntryId`） | ★ 下一批；投影机制已就位 |

---

## 6. 值得执行感受的用例

### 6.1 主脚本（免 API key、免联网，用临时目录里的真实 JSONL）

```bash
cd /Users/zkx/Desktop/wyb-workspace/mini-agent
.venv/bin/python examples/verify_batch3.py   # 7 个场景
.venv/bin/python examples/verify_batch2.py   # 批次二 7 个场景回归
.venv/bin/python examples/verify_batch1.py   # 批次一 6 个场景回归
```

| 场景 | 你会感受到什么 |
|---|---|
| 1 多轮记忆落盘 | 文件 = 1 header + 5 条 message；`parentId` 成链；第二次 run 的上下文含第一轮问答 |
| 2 重启恢复 | `SessionManager.open()` 重建 by_id 与叶子；第一次请求就带着旧问答，新 entry 接在原叶子之后 |
| 3 树与投影 | `branch(a)` 后 `build_path` 只剩 `[a, d]`，旧分支 `c` 仍在 entries 里；`get_tree()` 看分叉形状 |
| 4 分支重试 | `branch` 不写文件、行数不变；新分支的模型看不到旧分支后续；分支起点有两个子节点 |
| 5 分支摘要联动 | 摘要以 `role=summary` 进投影，经 `convert_to_llm` 变成一条 user 文本；模型看不到 "summary" 角色 |
| 6 写盘失败回滚 | 模拟磁盘写失败后内存三件套完整回滚，文件里没有半条 entry，后续追加的父节点是已落盘那条 |
| 7 回归与 CLI | 不传 manager 时行为不变；`main.py --tree` 打印全部 entry 和树 |

**建议动手改三处**：把场景 3 的 `branch(a)` 改成 `branch(b)`，观察路径和树怎么变；给 `build_projection` 加一种新 entry 类型（比如 `usage`，不产出消息），体会"哪些 entry 进上下文"是投影说了算；在 `main.py --resume --branch <id>` 里换个 entry id 跑一次，看上下文从哪一帧重建。

### 6.2 用 CLI 真实感受（配 key 后）

```bash
.venv/bin/python main.py --resume "笔记里 Agent 的终止条件是什么"
.venv/bin/python main.py --resume "那 Agentic RAG 呢"     # 看它是否带着上一轮历史
.venv/bin/python main.py --resume --tree                  # 打印会话树和当前路径
.venv/bin/python main.py --resume --branch <entry_id> "换个问法"  # 回到某轮重试
```

`--tree` 不需要 API key；想先造一份本地会话文件再观察树，可以：

```bash
.venv/bin/python -c "from session_store import SessionManager as S; m=S.continue_recent(); \
m.append_message({'role':'user','content':'第一个问题'}); \
print(m.get_session_file(), m.get_leaf_id())"
.venv/bin/python main.py --resume --tree
```

---

## 7. 学习深度

**必须掌握**
- append-only 日志 + `id`/`parentId` + 叶子指针；分支只是挪叶子。
- 上下文 = 从叶子到根的路径投影，不是存储结构本身。
- 「改投影不改历史」：压缩、分支、摘要都是追加 entry。
- 写盘失败必须回滚内存，否则出现悬空父节点。
- `message_end` 事件落盘，循环对持久化无感知。

**需要理解**
- `branch_summary` → `role=summary` → `convert_to_llm` 的 user 文本，串起功能 8 与 11。
- 空会话不建文件、首次 `"x"` 连 header 一次写的理由。
- 叶子指针不持久化带来的行为差异（重启后回到文件最后一条）。

**可跳过**
- `get_tree` 的分组实现、`continue_recent` 的文件名排序。
- `main.py` 的 argparse 参数组织。
- `_append_message_sync` 这个同步例外的工程细节（知道它存在即可）。

---

## 8. 自检问题

1. 两个分支共享前 5 轮；切到分支 B 后再追加消息，为什么 A 的后续没被删、却对模型不可见？
2. 为什么 `branch()` 不写文件？如果它写一条 "leaf" entry，会破坏什么简化？
3. 写盘失败时如果不回滚 `leaf_id`，下一次追加会产生什么文件内容？
4. `branch_summary` entry 是 `message` 吗？模型最终以什么角色看到它？
5. 为什么说「压缩只是追加一条 entry 改变投影」？`build_projection` 应该为 compaction entry 产出什么？
6. 想把存储从 JSONL 换成数据库，需要改循环吗？改哪里？

（第 5 题正好是下一批的入口。）
