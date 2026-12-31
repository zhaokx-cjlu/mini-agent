"""★ 会话持久化：append-only JSONL 里的树（功能 10，对应 pi `session-manager.ts`）。

问题 A：进程崩了、关了，对话要能恢复。消息、工具结果、系统提示都得落盘。
问题 B：用户想回到第 5 轮重新问。如果会话是一个数组，"回去重试"意味着
        要么覆盖后面的历史（丢掉旧分支），要么复制一份新文件（文件数爆炸）。

解法（和前端 event sourcing 同源）：**只追加的日志 + 树形链接 + 投影**
- 每条 entry 有 `id` 和 `parentId`，追加时父节点是"当前叶子"；文件只追加，从不改写已写的行。
- 分支 = 把叶子指针挪到某个旧节点，之后追加的 entry 自然成为它的另一个子节点，旧分支原地保留。
- 发给模型的上下文不是存的那个数组，而是**从叶子往根走一遍再投影**出来的。

一句话：**历史不可变，状态靠投影**。压缩、编辑重试、分支都不需要"修改"历史，
它们只是追加一条 entry 改变投影结果（下一批的压缩就是这么做的）。

文件格式（每行一个 JSON，首行是 header）：
    {"type":"session","version":1,"id":"...","timestamp":"...","cwd":"..."}
    {"type":"message","id":"a1b2c3d4","parentId":null,"timestamp":"...","message":{...}}
    {"type":"branch_summary","id":"...","parentId":"...","fromId":"...","summary":"..."}

刻意简化（对照 pi docs/session-format.md v3）：
- 不实现 model_change / thinking_level_change / context_edit / label / usage / custom 等 entry；
- 叶子指针只在内存里，`open()` 恢复时默认取文件最后一条 entry（分支切换不持久化）；
- 不做会话版本迁移、fork/clone 新文件、并发扫描。
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

# 默认存项目内的 sessions/ 目录：教学时可以直接打开文件看 JSONL。
# 已在 .gitignore 里忽略（本地会话数据不入库）；pi 则放在 ~/.pi/agent/sessions/--<cwd>--/。
DEFAULT_SESSION_DIR = Path(__file__).resolve().parent / "sessions"

BRANCH_SUMMARY_PREFIX = "另一条分支上探索过的进展（供本分支参考）：\n"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class SessionManager:
    """会话树的管理器：内存维护 `entries` + `by_id` + `leaf_id`，磁盘只追加行。"""

    def __init__(self, path: Path | None, header: dict | None = None):
        self._path: Path | None = path
        self._header: dict = header or {
            "type": "session", "version": 1, "id": str(uuid.uuid4()),
            "timestamp": _now(), "cwd": os.getcwd(),
        }
        self.entries: list[dict] = []       # 文件里的全部 entry（按追加顺序）
        self.by_id: dict[str, dict] = {}    # id → entry，O(1) 找父节点
        self.leaf_id: str | None = None     # 当前位置（分支只是挪它）
        self._created: bool = path is not None and path.exists()

    # ---------- 构造：create / open / continue_recent / in_memory ----------

    @classmethod
    def create(cls, session_dir: Path | str | None = None) -> "SessionManager":
        """新建一个会话（**空会话不建文件**，第一次 append 时才真正落盘）。"""
        directory = Path(session_dir) if session_dir else DEFAULT_SESSION_DIR
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jsonl"
        return cls(directory / filename)

    @classmethod
    def open(cls, path: Path | str) -> "SessionManager":
        """从 JSONL 文件恢复：逐行读 → 重建 by_id 与叶子指针。"""
        path = Path(path)
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines or json.loads(lines[0]).get("type") != "session":
            raise ValueError(f"不是合法的会话文件：{path}")
        manager = cls(path, header=json.loads(lines[0]))
        for line in lines[1:]:
            entry = json.loads(line)
            manager.entries.append(entry)
            manager.by_id[entry["id"]] = entry
            manager.leaf_id = entry["id"]  # 恢复时默认最后一条追加的 entry 为叶子
        # 教学点：写盘成功才可能成为父节点，所以文件里不该出现悬空 parentId
        for entry in manager.entries:
            parent = entry.get("parentId")
            if parent is not None and parent not in manager.by_id:
                raise ValueError(f"会话文件损坏：{entry['id']} 的 parentId 指向不存在的 {parent}")
        return manager

    @classmethod
    def continue_recent(cls, session_dir: Path | str | None = None) -> "SessionManager":
        """续最近一次会话；目录里没有文件时新建一个。"""
        directory = Path(session_dir) if session_dir else DEFAULT_SESSION_DIR
        files = sorted(directory.glob("*.jsonl")) if directory.exists() else []
        return cls.open(files[-1]) if files else cls.create(directory)

    @classmethod
    def in_memory(cls) -> "SessionManager":
        """不落盘的会话（测试用，等价于 pi 的 SessionManager.inMemory）。"""
        return cls(None)

    # ---------- 追加：内存先改，写盘失败就回滚 ----------

    def _new_entry(self, entry_type: str, payload: dict) -> dict:
        """构造一条 entry：父节点 = 当前叶子。"""
        return {
            "type": entry_type,
            "id": uuid.uuid4().hex[:8],
            "parentId": self.leaf_id,
            "timestamp": _now(),
            **payload,
        }

    def _persist(self, entry: dict) -> None:
        """写文件：首次用 "x"（已存在则失败）连 header 一起写，之后追加一行。"""
        if self._path is None:
            return  # in_memory 模式
        if not self._created:
            with open(self._path, "x", encoding="utf-8") as f:
                f.write(json.dumps(self._header, ensure_ascii=False) + "\n")
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._created = True
        else:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _append_entry(self, entry_type: str, payload: dict) -> str:
        """★ 唯一追加入口：内存先改 → 写盘 → 失败回滚。

        回滚那几行很关键：没写进文件的 entry 不能成为后续 entry 的父节点，
        否则文件里会出现指向缺失父节点的悬空链接，`open()` 时整份会话读不回来。
        """
        entry = self._new_entry(entry_type, payload)
        previous_leaf = self.leaf_id
        self.entries.append(entry)
        self.by_id[entry["id"]] = entry
        self.leaf_id = entry["id"]
        try:
            self._persist(entry)
        except Exception:
            self.entries.pop()
            self.by_id.pop(entry["id"], None)
            self.leaf_id = previous_leaf
            raise
        return entry["id"]

    def append_message(self, message: dict) -> str:
        """追加一条消息 entry，返回它的 id（分支要回到某一轮时用得上）。"""
        return self._append_entry("message", {"message": message})

    def append_branch_summary(self, from_id: str | None, summary: str) -> str:
        """切换分支时追加一条摘要，让新分支知道被放弃的那条探索过什么。"""
        return self._append_entry("branch_summary", {"fromId": from_id, "summary": summary})

    # ---------- 投影：从叶子走到根，再翻译成应用消息 ----------

    def build_path(self, leaf_id: str | None = None) -> list[dict]:
        """★ 10 行级别的树遍历：从叶子往根收集，再 reverse 成线性路径。"""
        path: list[dict] = []
        current = self.by_id.get(leaf_id or self.leaf_id) if (leaf_id or self.leaf_id) else None
        while current:
            path.append(current)
            parent = current.get("parentId")
            current = self.by_id.get(parent) if parent else None
        path.reverse()
        return path

    def build_projection(self, leaf_id: str | None = None) -> list[dict]:
        """★ 上下文 = 路径的投影，不是存储结构本身。

        entry → 应用消息（AgentMessage）的规则：
          message        → 原样（浅拷贝）
          branch_summary → `{"role": "summary", ...}`，再由 convert_to_llm 变成一条 user 文本
          其他 entry     → 不产出消息（留给后续批次的压缩/设置类 entry）
        """
        out: list[dict] = []
        for entry in self.build_path(leaf_id):
            if entry["type"] == "message":
                out.append(dict(entry["message"]))
            elif entry["type"] == "branch_summary":
                out.append({"role": "summary", "content": BRANCH_SUMMARY_PREFIX + entry["summary"]})
        return out

    # ---------- 分支与查询 ----------

    def branch(self, entry_id: str) -> None:
        """★ 分支 = 只挪一个指针（不写文件、不改历史）。

        下一次 `append_message` 的 parentId 就是这个 entry_id，旧分支原地保留。
        """
        if entry_id not in self.by_id:
            raise KeyError(f"分支起点不存在：{entry_id}")
        self.leaf_id = entry_id

    def get_tree(self) -> dict[str, list[str]]:
        """返回 `id → 子节点 id 列表`，给树视图/调试用（不参与上下文构建）。"""
        tree: dict[str, list[str]] = {eid: [] for eid in self.by_id}
        for entry in self.entries:
            parent = entry.get("parentId")
            if parent in tree:
                tree[parent].append(entry["id"])
        return tree

    def get_entries(self) -> list[dict]:
        return list(self.entries)

    def get_leaf_id(self) -> str | None:
        return self.leaf_id

    def get_session_file(self) -> Path | None:
        """返回 JSONL 路径；in_memory / 尚未落盘时可能是 None 或不存在的路径。"""
        return self._path

    def is_persisted(self) -> bool:
        return self._created
