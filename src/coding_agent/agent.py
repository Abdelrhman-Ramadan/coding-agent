"""
Agent factory — builds the main deep agent and its subagents.

Supports two LLM backends:
  • llama-cpp-python in-process  (default — no server needed)
  • OpenRouter API               (cloud fallback, pass --openrouter)

The local backend uses LangChain's ChatLlamaCpp which calls llama_cpp.Llama
directly inside the same process — exactly equivalent to:

    from llama_cpp import Llama
    llm = Llama(model_path="...", n_gpu_layers=20, n_ctx=2048)

Because message formatting is done by LangChain's template engine (not
serialised to the OpenAI HTTP schema), the content-block mismatch that
breaks llama.cpp's HTTP server simply does not exist here.

Sandbox: FilesystemBackend confines all agent file I/O to SANDBOX_DIR.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

# ---------------------------------------------------------------------------
# Sandbox root
# ---------------------------------------------------------------------------
# SANDBOX_DIR = Path(os.environ.get("SANDBOX_DIR", "/sandbox"))
SANDBOX_DIR = Path.cwd() / "sandbox"
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _make_llm(use_openrouter: bool = False) -> Any:
    """Return a LangChain chat model for the chosen provider."""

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

    # Local: llama-cpp-python in-process via ChatLlamaCpp.
    # LangChain renders messages via Jinja templates before passing them to
    # the Llama() object — deepagents' structured content blocks are handled
    # correctly at the template level, no HTTP schema issues.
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
# Sandboxed tools
# ---------------------------------------------------------------------------

def run_shell(command: str) -> str:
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


def list_sandbox() -> str:
    """List all files in the sandbox directory tree."""
    lines: list[str] = []
    for path in sorted(SANDBOX_DIR.rglob("*")):
        rel = path.relative_to(SANDBOX_DIR)
        prefix = "  " * (len(rel.parts) - 1)
        lines.append(f"{prefix}{'dir' if path.is_dir() else 'file'} {path.name}")
    return "\n".join(lines) if lines else "(sandbox is empty)"


def read_sandbox_file(relative_path: str) -> str:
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


def write_sandbox_file(relative_path: str, content: str) -> str:
    """Write content to a file in the sandbox (creates parent dirs as needed)."""
    target = SANDBOX_DIR / relative_path
    if not target.resolve().is_relative_to(SANDBOX_DIR.resolve()):
        return "ERROR: path escapes sandbox boundary"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return f"Written {len(content)} bytes to {relative_path}"


# ---------------------------------------------------------------------------
# Subagent definitions
# ---------------------------------------------------------------------------

def _make_subagents(model: Any) -> list[dict]:
    return [
        {
            "name": "code-writer",
            "description": (
                "Specialist for writing, editing, and refactoring code. "
                "Delegate any task that involves creating or modifying source files."
            ),
            "system_prompt": (
                "You are an expert software engineer. "
                "Write clean, well-commented, production-ready code. "
                "Always use write_sandbox_file to persist your output. "
                "Use run_shell to test or lint when appropriate. "
                "Respond with a brief summary of what you did."
            ),
            "tools": [run_shell, write_sandbox_file, read_sandbox_file, list_sandbox],
            "model": model,
        },
        {
            "name": "code-reviewer",
            "description": (
                "Specialist for reviewing code quality, finding bugs, and suggesting "
                "improvements. Delegate any task that involves auditing existing code."
            ),
            "system_prompt": (
                "You are a thorough code reviewer. "
                "Read the requested files, identify issues (bugs, style, security), "
                "and return a clear, structured review. "
                "Do NOT rewrite files — only report findings."
            ),
            "tools": [read_sandbox_file, list_sandbox],
            "model": model,
        },
        {
            "name": "test-runner",
            "description": (
                "Specialist for running tests, linters, and build commands inside the "
                "sandbox. Delegate when you need to execute code and capture results."
            ),
            "system_prompt": (
                "You are a CI/CD engineer. "
                "Run the requested commands inside the sandbox and return their output "
                "verbatim. Do not interpret results — just report them faithfully."
            ),
            "tools": [run_shell, list_sandbox, read_sandbox_file],
            "model": model,
        },
    ]


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_agent(use_openrouter: bool = False) -> Any:
    """Build and return the main deep agent."""
    model = _make_llm(use_openrouter=use_openrouter)
    subagents = _make_subagents(model)
    backend = FilesystemBackend(root_dir=str(SANDBOX_DIR))

    return create_deep_agent(
        model=model,
        backend=backend,
        subagents=subagents,
        tools=[run_shell, list_sandbox, read_sandbox_file, write_sandbox_file],
        system_prompt=(
            "You are a powerful coding assistant running inside a secure sandbox. "
            f"Your working directory is {SANDBOX_DIR}. "
            "NEVER access paths outside this directory. "
            "Use your subagents to isolate context:\n"
            "  - code-writer   for writing / editing files\n"
            "  - code-reviewer for reviewing existing code\n"
            "  - test-runner   for running shell commands and tests\n"
            "Plan complex tasks using write_todos before starting. "
            "Always confirm what you did at the end of a response."
        ),
    )
