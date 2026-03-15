"""
coding-agent CLI entrypoint.

Usage:
    coding-agent [--openrouter] [--no-tui] [--task "..."]

  --openrouter      Use OpenRouter instead of local llama.cpp
  --no-tui          Headless mode: run a single task and exit
  --task TEXT       Task to run in headless mode (requires --no-tui)
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()  # Load .env before anything else


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description="Local-first AI coding agent with TUI",
    )
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help="Use OpenRouter API instead of local llama.cpp",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Run headless (requires --task)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task string for headless mode",
    )
    args = parser.parse_args()

    if args.no_tui:
        _run_headless(args)
    else:
        _run_tui(args)


def _run_tui(args: argparse.Namespace) -> None:
    from coding_agent.tui import CodeM8App

    app = CodeM8App(use_openrouter=args.openrouter)
    app.run()


def _run_headless(args: argparse.Namespace) -> None:
    from coding_agent.agent import build_agent

    if not args.task:
        print("ERROR: --task is required in --no-tui mode", file=sys.stderr)
        sys.exit(1)

    print(f"[coding-agent] Running task: {args.task}")
    print("[coding-agent] Provider:", "OpenRouter" if args.openrouter else "llama.cpp (local)")

    agent = build_agent(use_openrouter=args.openrouter)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": args.task}]},
        config={"configurable": {"thread_id": "headless"}},
    )

    messages = result.get("messages", [])
    if messages:
        last = messages[-1]
        print("\n── Agent response ──\n")
        print(getattr(last, "content", str(last)))
    else:
        print("(no response)")


if __name__ == "__main__":
    main()
