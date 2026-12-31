"""入口：运行一次完整的 agent 对话。

用法：
    python main.py "你的问题"
    python main.py            # 交互式输入
"""

import asyncio
import sys

from agent import run_agent


def main() -> None:
    if len(sys.argv) >= 2:
        query = " ".join(sys.argv[1:])
    else:
        query = input("请输入问题: ").strip()
    if not query:
        return

    answer = asyncio.run(run_agent(query))
    print("\n===== 最终答案 =====")
    print(answer)


if __name__ == "__main__":
    main()
