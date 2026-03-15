"""
TUI for CodeM8 — styled after the deepagents CLI.

Layout (full dark terminal, no borders/panels):
┌──────────────────────────────────────────┐
│  Big pixel logo  (CodeM8)                │
│  meta line: version · thread · provider  │
├──────────────────────────────────────────┤
│                                          │
│  chat log  (scrollable, full width)      │
│                                          │
├──────────────────────────────────────────┤
│  ▌ input bar                             │
├──────────────────────────────────────────┤
│  status bar  path · tokens · busy        │
└──────────────────────────────────────────┘

Observable agent: every tool call, subagent spawn, todo update,
and streaming token is surfaced in the chat log in real time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rich.markup import escape
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.reactive import reactive
from textual.widgets import Input, Label, Static

from coding_agent.agent import SANDBOX_DIR, build_agent

__version__ = "v0.3.0"

# ---------------------------------------------------------------------------
# ANSI Shadow font ASCII logo  
# ---------------------------------------------------------------------------
# LOGO = r"""
#  ██████╗ ██████╗ ██████╗ ███████╗███╗   ███╗ █████╗ 
# ██╔════╝██╔═══██╗██╔══██╗██╔════╝████╗ ████║██╔══██╗
# ██║     ██║   ██║██║  ██║█████╗  ██╔████╔██║╚█████╔╝
# ██║     ██║   ██║██║  ██║██╔══╝  ██║╚██╔╝██║██╔══██╗
# ╚██████╗╚██████╔╝██████╔╝███████╗██║ ╚═╝ ██║╚█████╔╝
#  ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝╚═╝     ╚═╝ ╚════╝ 
#                                                     """

LOGO = (
    "  ██████╗ ██████╗ ██████╗ ███████╗███╗   ███╗ █████╗      ▄▀▀▀▀▀▄   \n"
    " ██╔════╝██╔═══██╗██╔══██╗██╔════╝████╗ ████║██╔══██╗     █ ◉ ◉ █   \n"
    " ██║     ██║   ██║██║  ██║█████╗  ██╔████╔██║╚█████╔╝     █  ▄  █   \n"
    " ██║     ██║   ██║██║  ██║██╔══╝  ██║╚██╔╝██║██╔══██╗    ▄█▀▀▀▀▀█▄  \n"
    " ╚██████╗╚██████╔╝██████╔╝███████╗██║ ╚═╝ ██║╚█████╔╝    █ ║   ║ █  \n"
    "  ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝╚═╝     ╚═╝ ╚════╝     ▀▄▀   ▀▄▀  \n"
)

# ---------------------------------------------------------------------------
# CSS  — dark green terminal palette, no chrome
# ---------------------------------------------------------------------------
CSS = """
Screen {
    background: #0d1a0d;
    color: #a8ffb0;
    layers: base overlay;
}

/* ── logo ── */
#logo {
    height: auto;
    padding: 1 2 0 2;
    color: #2dff6e;
    text-style: bold;
}

/* ── meta line ── */
#meta {
    height: 1;
    padding: 0 2;
    color: #4a8f52;
}

/* ── chat log ── */
#chat-log {
    height: 1fr;
    padding: 0 2;
    background: #0d1a0d;
    overflow-y: auto;
    overflow-x: hidden;
}
#chat-log Label {
    width: 100%;
    height: auto;
    padding: 0;
    background: transparent;
    color: #a8ffb0;
}

/* ── input bar ── */
#input-wrap {
    height: 3;
    background: #0d1a0d;
    border-top: solid #1e4d24;
    padding: 0 2;
    align: left middle;
}
#user-input {
    background: #0d1a0d;
    color: #2dff6e;
    border: none;
    padding: 0;
    width: 1fr;
}
#user-input:focus {
    border: none;
    background: #0d1a0d;
}

/* ── status bar ── */
#status-bar {
    height: 1;
    background: #1a3d1e;
    color: #4a8f52;
    padding: 0 2;
    content-align: left middle;
}
"""

# ---------------------------------------------------------------------------
# Helper: dim markup tag
# ---------------------------------------------------------------------------
def _dim(s: str) -> str:
    return f"[#4a8f52]{s}[/]"

def _green(s: str) -> str:
    return f"[bold #2dff6e]{s}[/]"

def _yellow(s: str) -> str:
    return f"[bold #e5c07b]{s}[/]"

def _red(s: str) -> str:
    return f"[bold #ff6e6e]{s}[/]"

def _cyan(s: str) -> str:
    return f"[bold #56d1d8]{s}[/]"

def _white(s: str) -> str:
    return f"[#d4f5d8]{s}[/]"


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class LogoWidget(Static):
    DEFAULT_CSS = """
    LogoWidget {
        height: auto;
        padding: 0;
    }
    """

    def on_mount(self) -> None:
        self.update(f"[bold #2dff6e]{LOGO}[/]")


class MetaLine(Static):
    DEFAULT_CSS = """
    MetaLine {
        height: 1;
        padding: 0 2;
        color: #4a8f52;
    }
    """

    def set_meta(self, thread_id: str, provider: str) -> None:
        self.update(
            f"  {_dim('LangSmith tracking: ')}[#4a8f52]\"codem8-cli\"[/]  "
            f"{_dim('Thread:')} [#4a8f52]{thread_id}[/]  "
            f"{_dim('Provider:')} [#4a8f52]{provider}[/]  "
            f"{_dim(__version__)}"
        )


class ChatLog(ScrollableContainer):
    """Scrollable full-width chat log."""

    DEFAULT_CSS = """
    ChatLog {
        height: 1fr;
        padding: 0 0;
        background: #0d1a0d;
        scrollbar-color: #1e4d24;
        scrollbar-color-hover: #2dff6e;
        scrollbar-size: 1 1;
    }
    ChatLog Label {
        width: 100%;
        height: auto;
        padding: 0 2;
        background: transparent;
    }
    """

    # Track total tokens shown (rough estimate for status bar)
    token_count: int = 0

    def push(self, markup: str, raw: str = "") -> None:
        """Mount a new Label with markup and scroll to bottom."""
        self.token_count += len((raw or markup).split())
        self.mount(Label(markup, markup=True))
        self.scroll_end(animate=False)

    # ------------------------------------------------------------------
    # Public message helpers
    # ------------------------------------------------------------------

    def user(self, text: str) -> None:
        safe = escape(text)
        self.push(f"{_dim('> ')} {_cyan(safe)}", raw=text)

    def assistant(self, text: str) -> None:
        safe = escape(text)
        # Blank line before, assistant text in default green
        self.push(f"")
        for line in safe.splitlines():
            self.push(f"  {_white(line)}", raw=line)
        self.push(f"")

    def system(self, text: str) -> None:
        safe = escape(text)
        self.push(_dim(f"  {safe}"))

    def tool_call(self, tool_name: str, args_preview: str) -> None:
        safe_name = escape(tool_name)
        safe_args = escape(args_preview[:120] + ("…" if len(args_preview) > 120 else ""))
        self.push(f"  {_dim('→ tool ')}[#56d1d8]{safe_name}[/] {_dim(safe_args)}")

    def tool_result(self, tool_name: str, result_preview: str) -> None:
        safe_name = escape(tool_name)
        safe_res  = escape(result_preview[:160] + ("…" if len(result_preview) > 160 else ""))
        self.push(f"  {_dim('← ')}[#4a8f52]{safe_name}:[/] {_dim(safe_res)}")

    def subagent(self, name: str, action: str) -> None:
        safe = escape(name)
        self.push(f"  {_dim('⇢ subagent ')}[#e5c07b]{safe}[/] {_dim(action)}")

    def todo(self, items: list[tuple[bool, str]]) -> None:
        self.push(_dim("  ── todos ──"))
        for done, text in items:
            mark = "✓" if done else "·"
            color = "#4a8f52" if done else "#a8ffb0"
            self.push(f"  [{color}]{mark} {escape(text)}[/]")

    def thinking(self) -> None:
        self.push(_dim("  …"))

    def error(self, text: str) -> None:
        safe = escape(text)
        self.push(_red(f"  ✗ {safe}"))

    def separator(self) -> None:
        self.push(_dim("  " + "─" * 60))


class StatusBar(Static):
    DEFAULT_CSS = """
    StatusBar {
        height: 1;
        background: #1a3d1e;
        color: #4a8f52;
        padding: 0 2;
        dock: bottom;
    }
    """

    def set_status(
        self,
        sandbox: str,
        tokens: int,
        busy: bool,
        provider: str,
    ) -> None:
        busy_str = "  [bold #2dff6e]● busy[/]" if busy else ""
        self.update(
            f" {sandbox}   {tokens} tokens   {provider}{busy_str}"
        )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

class CodeM8App(App):
    """CodeM8 — local coding agent TUI."""

    CSS = CSS
    TITLE = "CodeM8"

    BINDINGS = [
        ("ctrl+c", "quit",          "Quit"),
        ("ctrl+l", "clear",         "Clear"),
        ("ctrl+r", "toggle_router", "OpenRouter"),
        ("f1",     "help",          "Help"),
    ]

    use_openrouter: reactive[bool] = reactive(False)
    busy: reactive[bool]           = reactive(False)
    tokens: reactive[int]          = reactive(0)

    def __init__(self, use_openrouter: bool = False) -> None:
        super().__init__()
        self.use_openrouter = use_openrouter
        self._agent: Any = None
        self._thread_id = "codem8-main"
        self._provider = self._provider_label()

    def _provider_label(self) -> str:
        if self.use_openrouter:
            return f"openrouter/{os.environ.get('OPENROUTER_MODEL', 'gpt-4o-mini')}"
        mp = os.environ.get("LLAMACPP_MODEL_PATH", "")
        name = Path(mp).stem if mp else "local-model"
        return f"llama.cpp/{name}"

    # ------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield LogoWidget(id="logo")
        yield MetaLine(id="meta")
        yield ChatLog(id="chat-log")
        with Static(id="input-wrap"):
            yield Input(placeholder="▌ What would you like to build?", id="user-input")
        yield StatusBar(id="status-bar")

    def on_mount(self) -> None:
        meta = self.query_one(MetaLine)
        meta.set_meta(self._thread_id, self._provider)

        self._refresh_status()
        self._init_agent()

        log = self.query_one(ChatLog)
        log.system(f"CodeM8 ready  ·  sandbox: {SANDBOX_DIR}")
        log.system("Ctrl+R → toggle OpenRouter   F1 → help   Ctrl+C → quit")
        log.separator()

        self.query_one("#user-input", Input).focus()

    # ------------------------------------------------------------------
    # Agent init
    # ------------------------------------------------------------------

    def _init_agent(self) -> None:
        log = self.query_one(ChatLog)
        try:
            self._agent = build_agent(use_openrouter=self.use_openrouter)
        except Exception as exc:
            log.error(f"Agent init failed: {exc}")
            self._agent = None

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    @on(Input.Submitted, "#user-input")
    async def handle_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        self.query_one("#user-input", Input).value = ""

        log = self.query_one(ChatLog)
        if self.busy:
            log.system("Agent is busy — please wait…")
            return

        log.user(text)
        self.run_agent(text)

    # ------------------------------------------------------------------
    # Agent runner (background thread → TUI callbacks)
    # ------------------------------------------------------------------

    @work(thread=True)
    def run_agent(self, user_text: str) -> None:
        self.call_from_thread(self._set_busy, True)
        log = self.query_one(ChatLog)

        if self._agent is None:
            self.call_from_thread(log.error, "Agent not initialised.")
            self.call_from_thread(self._set_busy, False)
            return

        try:
            self.call_from_thread(log.thinking)

            seen_content: set[str] = set()
            final_text_parts: list[str] = []

            for chunk in self._agent.stream(
                {"messages": [{"role": "user", "content": user_text}]},
                config={"configurable": {"thread_id": self._thread_id}},
                stream_mode="values",
            ):
                messages = chunk.get("messages", [])
                if not messages:
                    continue

                last = messages[-1]
                msg_type = type(last).__name__

                # ── Tool call (agent decided to use a tool) ──────────────
                if hasattr(last, "tool_calls") and last.tool_calls:
                    for tc in last.tool_calls:
                        name = tc.get("name", "?")
                        args = str(tc.get("args", {}))
                        self.call_from_thread(log.tool_call, name, args)

                # ── Tool result ───────────────────────────────────────────
                elif msg_type == "ToolMessage":
                    tool_name = getattr(last, "name", "tool")
                    result = str(getattr(last, "content", ""))
                    preview = result[:200].replace("\n", " ")
                    self.call_from_thread(log.tool_result, tool_name, preview)

                # ── AI text response ──────────────────────────────────────
                elif hasattr(last, "content") and isinstance(last.content, str):
                    content = last.content.strip()
                    if content and content not in seen_content:
                        seen_content.add(content)
                        final_text_parts.append(content)

                # ── Subagent task ─────────────────────────────────────────
                agent_name = getattr(last, "name", None)
                if agent_name and agent_name != "CodeM8":
                    self.call_from_thread(log.subagent, agent_name, "running…")

                # ── Todo updates ──────────────────────────────────────────
                todos = chunk.get("todos")
                if todos:
                    items = []
                    for item in (todos if isinstance(todos, list) else []):
                        done = getattr(item, "done", False)
                        text_val = getattr(item, "content", str(item))
                        items.append((done, text_val))
                    if items:
                        self.call_from_thread(log.todo, items)

            # ── Final assistant reply ─────────────────────────────────────
            final = "\n".join(final_text_parts).strip()
            if final:
                self.call_from_thread(log.assistant, final)
            else:
                self.call_from_thread(log.system, "(done)")

            self.call_from_thread(log.separator)

        except Exception as exc:
            self.call_from_thread(log.error, str(exc))
        finally:
            self.call_from_thread(self._set_busy, False)

    # ------------------------------------------------------------------
    # Reactive helpers
    # ------------------------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        inp = self.query_one("#user-input", Input)
        inp.disabled = busy
        if not busy:
            inp.focus()
        self._refresh_status()

    def _refresh_status(self) -> None:
        log = self.query_one(ChatLog)
        sb  = self.query_one(StatusBar)
        sb.set_status(
            sandbox=str(SANDBOX_DIR),
            tokens=log.token_count,
            busy=self.busy,
            provider=self._provider,
        )

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_clear(self) -> None:
        log = self.query_one(ChatLog)
        log.remove_children()
        log.token_count = 0
        log.system("Chat cleared.")
        self._refresh_status()

    def action_toggle_router(self) -> None:
        if self.busy:
            return
        self.use_openrouter = not self.use_openrouter
        self._provider = self._provider_label()
        self._init_agent()
        self.query_one(MetaLine).set_meta(self._thread_id, self._provider)
        self._refresh_status()
        label = "OpenRouter" if self.use_openrouter else "local llama.cpp"
        self.query_one(ChatLog).system(f"Switched provider → {label}")

    def action_help(self) -> None:
        log = self.query_one(ChatLog)
        log.separator()
        log.system("Keybindings")
        log.system("  Enter    send message")
        log.system("  Ctrl+L   clear chat")
        log.system("  Ctrl+R   toggle OpenRouter / llama.cpp")
        log.system("  Ctrl+C   quit")
        log.system("  F1       this help")
        log.separator()
        log.system("Env vars")
        log.system("  LLAMACPP_MODEL_PATH   path to .gguf file")
        log.system("  LLAMACPP_N_GPU_LAYERS number of GPU layers (default 20)")
        log.system("  LLAMACPP_N_CTX        context length      (default 2048)")
        log.system("  OPENROUTER_API_KEY    OpenRouter API key")
        log.system("  OPENROUTER_MODEL      model slug          (default openai/gpt-4o-mini)")
        log.system("  SANDBOX_DIR           sandbox root path")
        log.separator()
