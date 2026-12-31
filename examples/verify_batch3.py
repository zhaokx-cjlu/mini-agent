"""批次三验证脚本：零 API key、零网络，用临时目录里的真实 JSONL 文件跑会话树。

复用批次一的 `FakeChat` / `text_response` / `check`（examples/verify_batch1.py）。
验证的是**持久化、投影与分支**，不是模型能力。

运行：
    cd /Users/zkx/Desktop/wyb-workspace/mini-agent
    .venv/bin/python examples/verify_batch3.py

七个场景：多轮记忆落盘、重启恢复、树与投影、分支重试、分支摘要联动、
写盘失败回滚、无 manager 回归与 CLI --tree。
"""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
from events import EventBus, log_subscriber
from examples.verify_batch1 import FakeChat, check, install_stub_tools, text_response
from session_store import SessionManager

ROOT = Path(__file__).resolve().parents[1]


def read_lines(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def entry_of(manager: SessionManager, predicate) -> dict:
    return next(e for e in manager.get_entries() if e["type"] == "message" and predicate(e["message"]))


async def case_1_persist_multiturn() -> None:
    print("\n" + "=" * 72)
    print("场景 1｜功能 9/10：多轮对话记忆 + append-only JSONL 落盘")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        fake = FakeChat(text_response("第一轮答案"), text_response("第二轮答案"))
        sess = agent.AgentSession(chat=fake, session_manager=mgr, events=EventBus([log_subscriber]))
        await sess.run("第一个问题")
        await sess.run("第二个问题")

        path = mgr.get_session_file()
        lines = read_lines(path)
        print("\n会话文件：", path)
        print("文件行数（含 header）：", len(lines))
        print("entry 链：", [(e["id"], e.get("parentId")) for e in lines[1:]])
        check(lines[0]["type"] == "session", "首行应为 session header")
        check(len(lines) == 6, "应为 1 header + 5 条消息（system/user/assistant/user/assistant）")
        check(lines[1].get("parentId") is None, "第一条 entry 的 parentId 应为 null")
        for prev, cur in zip(lines[1:], lines[2:]):
            check(cur["parentId"] == prev["id"], "线性会话里 parentId 应指向上一条")
        check("第一个问题" in str(fake.seen[1]) and "第一轮答案" in str(fake.seen[1]),
              "★ 第二次 run 的上下文应包含第一轮问答")
        print("观察点：每条消息都是一行 JSON、只追加；多轮记忆不再是内存里的临时数组。")


async def case_2_reopen() -> None:
    print("\n" + "=" * 72)
    print("场景 2｜重启恢复：open() 重建 by_id 与叶子，投影还原历史")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        fake = FakeChat(text_response("第一轮答案"))
        sess = agent.AgentSession(chat=fake, session_manager=mgr, events=EventBus([log_subscriber]))
        await sess.run("第一个问题")
        path, leaf = mgr.get_session_file(), mgr.get_leaf_id()

        mgr2 = SessionManager.open(path)
        check(mgr2.get_leaf_id() == leaf, "open() 应把文件最后一条 entry 恢复为叶子")
        original_ids = {e["id"] for e in mgr2.get_entries()}
        fake2 = FakeChat(text_response("恢复后的答案"))
        sess2 = agent.AgentSession(chat=fake2, session_manager=mgr2, events=EventBus([log_subscriber]))
        await sess2.run("继续追问")

        sent = str(fake2.seen[0])
        print("\n恢复后第 1 轮看到的角色：", [m.get("role") for m in fake2.seen[0]])
        check("第一个问题" in sent and "第一轮答案" in sent, "投影应还原之前的问答")
        new_entries = [e for e in read_lines(path)[1:] if e["id"] not in original_ids]
        print("恢复后新追加的 entry：", [(e["id"], e["parentId"]) for e in new_entries])
        check(new_entries and new_entries[0]["parentId"] == leaf,
              "恢复后第一条新 entry 应接在原叶子之后")
        check(all(b["parentId"] == a["id"] for a, b in zip(new_entries, new_entries[1:])),
              "新 entry 之间应继续成链")
        print("观察点：进程没了、历史还在；上下文是「叶子 → 根」走出来的投影。")


async def case_3_tree_projection() -> None:
    print("\n" + "=" * 72)
    print("场景 3｜树与投影：分支之后，旧分支 entry 原地保留但不在路径里")
    print("=" * 72)
    mgr = SessionManager.in_memory()
    a = mgr.append_message({"role": "system", "content": "sys"})
    b = mgr.append_message({"role": "user", "content": "问题"})
    c = mgr.append_message({"role": "assistant", "content": "旧分支答案"})
    mgr.branch(a)
    d = mgr.append_message({"role": "user", "content": "换个问法"})

    print("\n文件顺序的全部 entry：", [e["id"] for e in mgr.get_entries()])
    print("从新叶子到根的路径：", [e["id"] for e in mgr.build_path()])
    print("树：", mgr.get_tree())
    check([e["id"] for e in mgr.build_path()] == [a, d], "路径应只含根到新叶子")
    check(mgr.get_tree()[a] == [b, d], "根应有两个子节点（分叉）")
    check(mgr.get_tree()[b] == [c], "旧分支的链仍在")
    projected = mgr.build_projection()
    check("旧分支答案" not in str(projected) and "换个问法" in str(projected),
          "投影只反映当前路径")
    check(len(mgr.get_entries()) == 4, "★ append-only：branch 不删任何 entry")
    print("观察点：分支只是把叶子指针挪到 a；c 还在文件里，只是走不到它。")


async def case_4_branch_retry() -> None:
    print("\n" + "=" * 72)
    print("场景 4｜功能 11：回到某轮重试，旧分支不删，新分支成为另一个子节点")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        fake = FakeChat(text_response("第一轮答案"), text_response("第二轮答案"), text_response("新分支答案"))
        sess = agent.AgentSession(chat=fake, session_manager=mgr, events=EventBus([log_subscriber]))
        await sess.run("第一个问题")
        await sess.run("第二个问题")

        target = entry_of(mgr, lambda m: m.get("content") == "第一个问题")
        lines_before = len(read_lines(mgr.get_session_file()))
        sess.branch(target["id"])
        print("\n切到分支起点：", target["id"], "| 当前叶子：", mgr.get_leaf_id())
        print("刷新后的内部历史：", [m.get("role") for m in sess.messages])
        check(mgr.get_leaf_id() == target["id"], "branch 只挪叶子指针")
        check(len(read_lines(mgr.get_session_file())) == lines_before, "branch 不写文件")
        await sess.run("换个问法")

        lines_after = read_lines(mgr.get_session_file())
        print("分支后文件行数：", lines_before, "→", len(lines_after))
        check(len(lines_after) > lines_before, "新分支应追加新 entry")
        check(entry_of(mgr, lambda m: m.get("content") == "第一轮答案")["id"] in [e["id"] for e in lines_after[1:]],
              "旧分支答案仍在文件里")
        check("第二轮答案" not in str(fake.seen[2]), "新分支的模型看不到旧分支后续")
        tree = mgr.get_tree()
        check(len(tree[target["id"]]) == 2, "分支起点应有两个子节点")
        print("观察点：回到第 N 轮重试 = 挪指针 + 用投影刷新会话，不需要复制文件。")


async def case_5_branch_summary() -> None:
    print("\n" + "=" * 72)
    print("场景 5｜分支摘要联动功能 8：summary entry → convert_to_llm 的 user 文本")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        fake = FakeChat(text_response("旧分支答案"), text_response("新分支答案"))
        sess = agent.AgentSession(chat=fake, session_manager=mgr, events=EventBus([log_subscriber]))
        await sess.run("第一个问题")
        target = entry_of(mgr, lambda m: m.get("role") == "system")

        sess.branch_with_summary(target["id"], "旧分支查过 A 方案，结论是不适用")
        print("\n投影里的角色：", [m.get("role") for m in sess.messages])
        check("summary" in [m.get("role") for m in sess.messages], "摘要应作为应用消息出现在投影里")
        await sess.run("换个问法")

        sent = str(fake.seen[1])
        check("以下是之前对话的摘要" in sent and "A 方案" in sent,
              "★ 摘要经 convert_to_llm 变成一条 user 文本进上下文")
        check('"role": "summary"' not in sent, "模型不认识 summary 这个角色")
        print("观察点：模型不知道发生过分支/摘要，只看到一段「之前的历史总结」。")


async def case_6_persist_rollback() -> None:
    print("\n" + "=" * 72)
    print("场景 6｜写盘失败回滚内存：不产生悬空父节点")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        first = mgr.append_message({"role": "system", "content": "sys"})
        snapshot = (len(mgr.get_entries()), set(mgr.by_id), mgr.get_leaf_id())

        with patch.object(mgr, "_persist", side_effect=OSError("模拟磁盘写失败")):
            try:
                mgr.append_message({"role": "user", "content": "写不进去"})
            except OSError:
                print("\n写盘异常已按预期抛出")
            else:
                raise AssertionError("写盘失败应向上抛出")
        check((len(mgr.get_entries()), set(mgr.by_id), mgr.get_leaf_id()) == snapshot,
              "★ 内存状态应完整回滚")
        check(len(read_lines(mgr.get_session_file())) == 2, "文件里不该有半条 entry")

        second = mgr.append_message({"role": "user", "content": "写成功了"})
        parents = [e["parentId"] for e in mgr.get_entries()]
        print("恢复后 entry 的 parentId：", parents)
        check(parents == [None, first], "后续 entry 的父节点必须是已落盘的 first")
        check(second != first, "新 entry 拿到自己的 id")
        print("观察点：内存先改、写盘失败就回滚，否则文件里会出现指向缺失父节点的 entry。")


async def case_7_backward_compat_and_cli() -> None:
    print("\n" + "=" * 72)
    print("场景 7｜回归：无 manager 时行为不变；CLI --tree 可观察会话树")
    print("=" * 72)
    fake = FakeChat(text_response("答案"))
    answer = await agent.run_agent("问题", chat=fake, events=EventBus([log_subscriber]))
    check(answer == "答案", "run_agent 不传 manager 应与批次二一致")

    with tempfile.TemporaryDirectory() as d:
        mgr = SessionManager.create(d)
        mgr.append_message({"role": "system", "content": "sys"})
        mgr.append_message({"role": "user", "content": "问题"})
        mgr.branch(mgr.get_entries()[0]["id"])
        mgr.append_message({"role": "user", "content": "另一问法"})
        out = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), "--session", str(mgr.get_session_file()), "--tree"],
            capture_output=True, text=True, check=True,
        ).stdout
        print("\nCLI --tree 输出：\n", out)
        check("当前叶子" in out and "树（id → 子节点）" in out, "CLI 应打印树")
        check("另一问法" in out, "CLI 应列出所有 entry（含另一分支）")
    print("观察点：默认入口不落盘；带 --session/--resume 才挂 SessionManager。")


async def main() -> None:
    install_stub_tools()
    cases = [
        ("多轮记忆落盘", case_1_persist_multiturn),
        ("重启恢复", case_2_reopen),
        ("树与投影", case_3_tree_projection),
        ("分支重试", case_4_branch_retry),
        ("分支摘要联动", case_5_branch_summary),
        ("写盘失败回滚", case_6_persist_rollback),
        ("回归与 CLI", case_7_backward_compat_and_cli),
    ]
    passed = 0
    for name, fn in cases:
        try:
            await fn()
            passed += 1
            print(f"\n>>> {name}: PASS")
        except AssertionError as e:
            print(f"\n>>> {name}: FAIL — {e}")
    print("\n" + "=" * 72)
    print(f"批次三验证汇总：{passed}/{len(cases)} 个场景通过")
    print("=" * 72)
    if passed != len(cases):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
