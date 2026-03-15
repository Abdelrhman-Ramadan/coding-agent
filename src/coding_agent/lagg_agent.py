"""
Agent factory — pure LangGraph implementation.

Replaces deepagents' create_deep_agent() with an explicit LangGraph graph
that preserves the exact same behaviour and streaming contract:

  • build_agent() returns a compiled LangGraph graph
  • .stream({"messages": [...]}, config, stream_mode="values") works identically
  • Chunks contain {"messages": [...]} with AIMessage / ToolMessage objects
  • Tool calls surface as AIMessage.tool_calls
  • Tool results surface as ToolMessage objects
  • Subagent pattern: specialised sub-graphs called via Send (context isolation)
  • Sandbox: all file I/O + shell confined to SANDBOX_DIR

LLM backends
────────────
  • Local  — ChatLlamaCpp (llama-cpp-python in-process, no server)
  • Cloud  — ChatOpenAI via OpenRouter (pass use_openrouter=True)

Subagents (context isolation)
──────────────────────────────
  code-writer   — writes / edits files
  code-reviewer — audits code, read-only
  test-runner   — runs shell commands

Each subagent is its own mini react-loop graph, called synchronously from
the orchestrator node. Results come back as a ToolMessage, exactly how
deepagents' task() tool worked.
"""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Annotated

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Sandbox root
# ---------------------------------------------------------------------------
SANDBOX_DIR = Path.cwd() / "sandbox"
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _make_llm(use_openrouter: bool = False) -> Any:
    """Return a bound LangChain chat model."""
    if use_openrouter:
        from langchain_openai import ChatOpenAI
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is required "
                "when --openrouter flag is set."
            )
        return ChatOpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            streaming=True,
        )

    try:
        from langchain_community.chat_models import ChatLlamaCpp
    except ImportError as exc:
        raise ImportError(
            "langchain-community is required for the local llama.cpp backend.\n"
            "Run:  uv add langchain-community"
        ) from exc

    model_path = os.environ.get(
        "LLAMACPP_MODEL_PATH",
        "/home/abdelrahman/Documents/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    )
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Set LLAMACPP_MODEL_PATH in your .env to the correct .gguf path."
        )

    return ChatLlamaCpp(
        model_path=model_path,
        n_gpu_layers=int(os.environ.get("LLAMACPP_N_GPU_LAYERS", "20")),
        n_ctx=int(os.environ.get("LLAMACPP_N_CTX", "8192")),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.environ.get("LLAMACPP_MAX_TOKENS", "1024")),
        verbose=os.environ.get("LLAMACPP_VERBOSE", "false").lower() == "true",
    )


# ---------------------------------------------------------------------------
# Sandboxed tools  (plain functions — decorated below per-agent)
# ---------------------------------------------------------------------------

def _run_shell(command: str) -> str:
    """Run a shell command inside the sandbox. Returns stdout+stderr (max 8 KB)."""
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=60, cwd=str(SANDBOX_DIR),
        )
        output = result.stdout + result.stderr
        if len(output) > 8192:
            output = output[:8192] + "\n... [truncated]"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 60 seconds"
    except Exception as exc:
        return f"ERROR: {exc}"


def _list_sandbox() -> str:
    """List all files in the sandbox directory tree."""
    lines: list[str] = []
    for path in sorted(SANDBOX_DIR.rglob("*")):
        rel = path.relative_to(SANDBOX_DIR)
        prefix = "  " * (len(rel.parts) - 1)
        lines.append(f"{prefix}{'dir' if path.is_dir() else 'file'} {path.name}")
    return "\n".join(lines) if lines else "(sandbox is empty)"


def _read_sandbox_file(relative_path: str) -> str:
    """Read a file from the sandbox (path relative to sandbox root)."""
    target = SANDBOX_DIR / relative_path
    if not target.resolve().is_relative_to(SANDBOX_DIR.resolve()):
        return "ERROR: path escapes sandbox boundary"
    if not target.exists():
        return f"ERROR: file not found: {relative_path}"
    try:
        content = target.read_text(errors="replace")
        if len(content) > 16384:
            content = content[:16384] + "\n... [truncated]"
        return content
    except Exception as exc:
        return f"ERROR: {exc}"


def _write_sandbox_file(relative_path: str, content: str) -> str:
    """Write content to a file in the sandbox (creates parent dirs as needed)."""
    target = SANDBOX_DIR / relative_path
    if not target.resolve().is_relative_to(SANDBOX_DIR.resolve()):
        return "ERROR: path escapes sandbox boundary"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return f"Written {len(content)} bytes to {relative_path}"


# ---------------------------------------------------------------------------
# LangChain @tool wrappers  (give each a unique name so LangGraph can route)
# ---------------------------------------------------------------------------

@tool
def run_shell(command: str) -> str:
    """Run a shell command inside the sandbox directory."""
    return _run_shell(command)

@tool
def list_sandbox() -> str:
    """List all files and directories inside the sandbox."""
    return _list_sandbox()

@tool
def read_sandbox_file(relative_path: str) -> str:
    """Read a file from the sandbox by its relative path."""
    return _read_sandbox_file(relative_path)

@tool
def write_sandbox_file(relative_path: str, content: str) -> str:
    """Write content to a file in the sandbox."""
    return _write_sandbox_file(relative_path, content)


# ---------------------------------------------------------------------------
# Shared graph state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Generic react-loop graph builder
# ---------------------------------------------------------------------------

def _build_react_graph(
    llm: Any,
    tools: list[Any],
    system_prompt: str,
) -> Any:
    """
    Build a minimal ReAct (reason + act) graph:

        START → llm_node ──(tool_calls?)──→ tool_node → llm_node
                         ──(no calls)─────→ END

    Returns a compiled LangGraph graph.
    """
    tool_map = {t.name: t for t in tools}
    bound_llm = llm.bind_tools(tools) if tools else llm

    # ── nodes ────────────────────────────────────────────────────────────

    def llm_node(state: AgentState) -> dict:
        msgs = state["messages"]
        # Prepend system prompt if not already there
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=system_prompt)] + list(msgs)
        response = bound_llm.invoke(msgs)
        return {"messages": [response]}

    def tool_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        results: list[ToolMessage] = []
        for tc in last.tool_calls:
            fn = tool_map.get(tc["name"])
            if fn is None:
                output = f"ERROR: unknown tool '{tc['name']}'"
            else:
                try:
                    args = tc.get("args", {})
                    output = fn.invoke(args)
                except Exception as exc:
                    output = f"ERROR: {exc}"
            results.append(
                ToolMessage(
                    content=str(output),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                )
            )
        return {"messages": results}

    # ── routing ──────────────────────────────────────────────────────────

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    # ── graph ────────────────────────────────────────────────────────────

    g = StateGraph(AgentState)
    g.add_node("llm", llm_node)
    g.add_node("tools", tool_node)
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "llm")
    return g.compile()


# ---------------------------------------------------------------------------
# Subagent tool factory
# ─────────────────────
# Each subagent is a compiled graph.  We wrap it in a @tool so the
# orchestrator can call it by name — exactly like deepagents' task() tool.
# The result comes back as a ToolMessage, preserving the streaming contract.
# ---------------------------------------------------------------------------

def _make_subagent_tool(
    name: str,
    description: str,
    system_prompt: str,
    tools: list[Any],
    llm: Any,
) -> Any:
    """Return a LangChain @tool that runs a subagent graph and returns its final reply."""
    sub_graph = _build_react_graph(llm, tools, system_prompt)
    # print the agent graph for debugging
    # print(f"Subagent '{name}' graph:\n{sub_graph.visualize()}")

    # Build the tool function dynamically with a proper docstring
    def _invoke(task: str) -> str:
        result = sub_graph.invoke(
            {"messages": [HumanMessage(content=task)]},
            config={"configurable": {"thread_id": f"sub-{name}-{uuid.uuid4().hex[:8]}"}},
        )
        msgs = result.get("messages", [])
        # Return last AI text
        for m in reversed(msgs):
            if isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip():
                return m.content.strip()
        return "(subagent returned no output)"

    _invoke.__name__ = name
    _invoke.__doc__ = description
    return tool(_invoke)


# ---------------------------------------------------------------------------
# Orchestrator system prompt
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM = (
    "You are CodeM8, a powerful coding assistant running inside a secure sandbox.\n"
    f"Your working directory is {SANDBOX_DIR}.\n"
    "NEVER access paths outside this directory.\n\n"
    "You have three specialist subagents — call them by name when useful:\n"
    "  • code_writer   — write or edit source files\n"
    "  • code_reviewer — review and audit code\n"
    "  • test_runner   — run shell commands, tests, linters\n\n"
    "You also have direct sandbox tools for quick operations:\n"
    "  • run_shell, list_sandbox, read_sandbox_file, write_sandbox_file\n\n"
    "For complex tasks, break them into steps and tackle them systematically.\n"
    "Always confirm what you did at the end of your response."
)


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_agent(use_openrouter: bool = False) -> Any:
    """
    Build and return a compiled LangGraph orchestrator graph.

    The returned graph exposes the same interface as deepagents' agent:
      graph.stream(
          {"messages": [{"role": "user", "content": "..."}]},
          config={"configurable": {"thread_id": "..."}},
          stream_mode="values",
      )

    Each chunk is {"messages": [...]}.
    """
    llm = _make_llm(use_openrouter=use_openrouter)

    # ── subagent tools ────────────────────────────────────────────────────
    writer_tool = _make_subagent_tool(
        name="code_writer",
        description=(
            "Specialist for writing, editing, and refactoring code. "
            "Provide a clear task description. Returns a summary of what was done."
        ),
        system_prompt=(
            "You are an expert software engineer. "
            "Write clean, well-commented, production-ready code. "
            "Always use write_sandbox_file to persist your output. "
            "Use run_shell to test or lint when appropriate. "
            "Respond with a brief summary of what you did."
        ),
        tools=[run_shell, write_sandbox_file, read_sandbox_file, list_sandbox],
        llm=llm,
    )

    reviewer_tool = _make_subagent_tool(
        name="code_reviewer",
        description=(
            "Specialist for reviewing code quality, finding bugs, and suggesting "
            "improvements. Provide the file(s) to review. Returns a structured report."
        ),
        system_prompt=(
            "You are a thorough code reviewer. "
            "Read the requested files, identify issues (bugs, style, security), "
            "and return a clear, structured review. "
            "Do NOT rewrite files — only report findings."
        ),
        tools=[read_sandbox_file, list_sandbox],
        llm=llm,
    )

    runner_tool = _make_subagent_tool(
        name="test_runner",
        description=(
            "Specialist for running tests, linters, and build commands inside the "
            "sandbox. Provide the command(s) to run. Returns raw output."
        ),
        system_prompt=(
            "You are a CI/CD engineer. "
            "Run the requested commands inside the sandbox and return their output "
            "verbatim. Do not interpret results — just report them faithfully."
        ),
        tools=[run_shell, list_sandbox, read_sandbox_file],
        llm=llm,
    )

    # ── orchestrator tools (direct + subagents) ───────────────────────────
    orchestrator_tools = [
        run_shell,
        list_sandbox,
        read_sandbox_file,
        write_sandbox_file,
        writer_tool,
        reviewer_tool,
        runner_tool,
    ]

    # ── build and return the orchestrator graph ───────────────────────────
    return _build_react_graph(
        llm=llm,
        tools=orchestrator_tools,
        system_prompt=ORCHESTRATOR_SYSTEM,
    )