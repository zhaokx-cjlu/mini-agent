"""入口：运行一次完整的 agent 对话，可选 JSONL 会话持久化与分支。

用法（不带任何会话参数时，行为与原始 demo 一致，不落盘）：
    python main.py "你的问题"
    python main.py                                  # 交互式输入
    python main.py --resume "继续追问"               # 续最近一次会话
    python main.py --resume --tree                   # 打印最近会话的树（不跑模型）
    python main.py --session sessions/xxx.jsonl "继续"
    python main.py --resume --branch <entry_id> "换个问法重试"

会话文件默认在项目内 sessions/ 目录（已 .gitignore），可直接打开看 JSONL。
"""

import argparse
import asyncio

from agent import AgentSession
from session_store import SessionManager


def _print_tree(manager: SessionManager) -> None:
    """把 append-only 树打印成可读清单，方便感受「分支只是挪指针」。"""
    print(f"会话文件: {manager.get_session_file()}")
    print(f"当前叶子: {manager.get_leaf_id()}")
    print("entries（文件顺序，只追加不改）:")
    for entry in manager.get_entries():
        if entry["type"] == "message":
            msg = entry["message"]
            brief = str(msg.get("content") or msg.get("tool_calls") or "")[:60].replace("\n", " ")
            label = f"message {msg.get('role')}: {brief}"
        elif entry["type"] == "branch_summary":
            label = f"branch_summary: {entry['summary'][:60]}"
        else:
            label = entry["type"]
        print(f"  {entry['id']}  parent={entry.get('parentId')}  {label}")
    print("\n树（id → 子节点）:", manager.get_tree())
    print("当前路径（叶子 → 根投影）:", [e["id"] for e in manager.build_path()])


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-Agent：可选 JSONL 会话与分支")
    parser.add_argument("query", nargs="*", help="问题；不填则交互式输入")
    parser.add_argument("--session", help="指定会话 JSONL 文件路径")
    parser.add_argument("--resume", action="store_true", help="续最近一次会话；没有则新建")
    parser.add_argument("--branch", metavar="ENTRY_ID", help="先回到该 entry 再开始新分支")
    parser.add_argument("--tree", action="store_true", help="只打印会话树，不调模型")
    args = parser.parse_args()

    # 只有显式带了会话参数才挂 SessionManager，保证默认路径完全兼容旧 demo
    manager: SessionManager | None = None
    if args.session or args.resume or args.branch or args.tree:
        manager = SessionManager.open(args.session) if args.session else SessionManager.continue_recent()

    if args.tree:
        _print_tree(manager)
        return

    query = " ".join(args.query).strip() or input("请输入问题: ").strip()
    if not query:
        return

    session = AgentSession(session_manager=manager)
    if args.branch:
        session.branch(args.branch)
        print(f"已切到分支起点 {args.branch}，上下文从该轮投影重建。")

    answer = asyncio.run(session.run(query))
    print("\n===== 最终答案 =====")
    print(answer)
    if manager:
        print(f"\n会话文件: {manager.get_session_file()}  叶子: {manager.get_leaf_id()}")


if __name__ == "__main__":
    main()
