#!/usr/bin/env python3
"""
OpenClaw - Terminal AI coding assistant (Claude Code-style)
Run `openclaw` in any project directory.
"""

import asyncio
import difflib
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

# Always load .env from the openclaw install dir (not CWD)
_OPENCLAW_DIR = Path(__file__).parent
load_dotenv(_OPENCLAW_DIR / ".env")


# ── ANSI colours ──────────────────────────────────────────────────────────────
class C:
    RED    = "\033[31m"
    GREEN  = "\033[32m"
    YELLOW = "\033[33m"
    BLUE   = "\033[34m"
    CYAN   = "\033[36m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    RESET  = "\033[0m"


# ── File scanning ─────────────────────────────────────────────────────────────
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".pytest_cache", ".mypy_cache", ".tox",
}
SKIP_EXTS = {
    ".pyc", ".pyo", ".so", ".o", ".a", ".dll", ".lib",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".ico", ".svg",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".pdf", ".db", ".sqlite", ".sqlite3",
    ".lock",  # package-lock.json / poetry.lock are too large
}
MAX_FILE_BYTES  = 40_000   # skip files larger than this
MAX_TOTAL_BYTES = 150_000  # stop collecting after this much total context


def collect_files(root: Path) -> Dict[str, str]:
    """Recursively collect readable text files under root."""
    files: Dict[str, str] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        # Skip hidden paths and known junk dirs
        parts = path.relative_to(root).parts
        if any(p.startswith(".") or p in SKIP_DIRS for p in parts):
            continue
        if path.suffix.lower() in SKIP_EXTS:
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, PermissionError, OSError):
            continue
        rel = str(path.relative_to(root))
        total += len(text)
        if total > MAX_TOTAL_BYTES:
            break
        files[rel] = text
    return files


def build_file_context(files: Dict[str, str]) -> str:
    parts = []
    for name, content in files.items():
        parts.append(f"=== {name} ===\n{content}")
    return "\n\n".join(parts)


# ── LLM prompt / response parsing ────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are OpenClaw, a terminal AI coding assistant.

When asked to change code, respond like this:

1. A brief explanation of what you will change (1-3 sentences).

2. For each file that needs to be modified:
MODIFY: path/to/file.ext
```
<complete new file content>
```

3. For brand-new files:
CREATE: path/to/newfile.ext
```
<complete file content>
```

Rules:
- Always output the COMPLETE new file content — never partial snippets.
- Only include files that actually change.
- If no file changes are needed, just reply conversationally.
- Do not use markdown headers or bullet lists in explanations — keep it concise.
"""

_CHANGE_RE = re.compile(
    r"^(MODIFY|CREATE):\s*(.+?)\s*\n```[^\n]*\n(.*?)```",
    re.MULTILINE | re.DOTALL,
)


def parse_changes(response: str) -> List[Tuple[str, str, str]]:
    """Return list of (action, filepath, new_content) from LLM response."""
    results = []
    for m in _CHANGE_RE.finditer(response):
        action   = m.group(1)
        filepath = m.group(2).strip()
        content  = m.group(3)
        if content.endswith("\n"):
            content = content[:-1]
        results.append((action, filepath, content))
    return results


def strip_change_blocks(text: str) -> str:
    return _CHANGE_RE.sub("", text).strip()


# ── Diff display ──────────────────────────────────────────────────────────────
def colored_diff(old: str, new: str, filename: str) -> str:
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = list(difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        lineterm="",
    ))
    if not diff:
        return ""
    out = []
    for line in diff:
        if line.startswith(("+++", "---")):
            out.append(C.BOLD + line + C.RESET)
        elif line.startswith("@@"):
            out.append(C.CYAN + line + C.RESET)
        elif line.startswith("+"):
            out.append(C.GREEN + line + C.RESET)
        elif line.startswith("-"):
            out.append(C.RED + line + C.RESET)
        else:
            out.append(C.DIM + line + C.RESET)
    return "\n".join(out)


# ── User prompt helper ────────────────────────────────────────────────────────
def ask_yn(label: str) -> Optional[bool]:
    """Return True=apply, False=skip, None=quit-all."""
    while True:
        ans = input(f"  Apply {C.BOLD}{label}{C.RESET}? [y/n/q] ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        if ans in ("q", "quit"):
            return None


# ── Main REPL ─────────────────────────────────────────────────────────────────
async def repl() -> None:
    # Import LLM clients from agentic_coding.py
    sys.path.insert(0, str(_OPENCLAW_DIR))
    from agentic_coding import create_llm_clients_from_env

    cwd     = Path.cwd()
    clients = create_llm_clients_from_env()
    names   = [c.__class__.__name__.replace("Client", "") for c in clients]

    print(f"\n{C.BOLD}{C.BLUE}OpenClaw{C.RESET}  {C.DIM}AI coding assistant{C.RESET}")
    print(f"{C.DIM}  Directory : {cwd}{C.RESET}")
    print(f"{C.DIM}  Models    : {' → '.join(names)}{C.RESET}")
    print(f"{C.DIM}  /help for commands   Ctrl-C to quit{C.RESET}\n")

    history: List[Dict] = []   # short conversation memory

    while True:
        try:
            user_input = input(f"{C.BOLD}{C.GREEN}openclaw>{C.RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{C.DIM}Bye!{C.RESET}")
            break

        if not user_input:
            continue

        # ── Built-in commands ──────────────────────────────────────────────
        if user_input in ("/quit", "/exit", "quit", "exit"):
            print(f"{C.DIM}Bye!{C.RESET}")
            break

        if user_input == "/help":
            print(f"""
{C.BOLD}Commands:{C.RESET}
  /files    List files currently sent to the LLM as context
  /clear    Clear conversation history
  /models   Show model priority order
  /quit     Exit

{C.BOLD}Usage:{C.RESET}
  Just type what you want to do, e.g.
    "add type hints to utils.py"
    "write pytest tests for the parser"
    "refactor the DB class to use async/await"
""")
            continue

        if user_input == "/files":
            files = collect_files(cwd)
            print(f"\n{C.BOLD}Context files ({len(files)}):{C.RESET}")
            for f in files:
                print(f"  {C.DIM}{f}{C.RESET}")
            print()
            continue

        if user_input == "/clear":
            history.clear()
            print(f"{C.DIM}History cleared.{C.RESET}\n")
            continue

        if user_input == "/models":
            import subprocess
            subprocess.run([sys.executable, str(_OPENCLAW_DIR / "models.py"), "list"])
            print()
            continue

        # ── Build prompt ───────────────────────────────────────────────────
        files        = collect_files(cwd)
        file_context = build_file_context(files)

        hist_text = ""
        if history:
            hist_text = "Recent conversation:\n"
            for turn in history[-6:]:
                snippet = turn["content"][:400].replace("\n", " ")
                hist_text += f"{turn['role'].upper()}: {snippet}\n"
            hist_text += "\n"

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Project files:\n{file_context}\n\n"
            f"{hist_text}"
            f"USER REQUEST: {user_input}"
        )

        # ── Call LLM (fallback chain) ──────────────────────────────────────
        print(f"{C.DIM}Thinking…{C.RESET}")
        response = None
        for client in clients:
            try:
                response = await client.generate(prompt, max_tokens=4000)
                break
            except Exception as e:
                cname = client.__class__.__name__.replace("Client", "")
                print(f"{C.DIM}  [{cname} failed: {e}]{C.RESET}")

        if response is None:
            print(f"{C.RED}All models failed. Check your .env and Ollama status.{C.RESET}\n")
            continue

        # ── Parse + display ────────────────────────────────────────────────
        changes      = parse_changes(response)
        explanation  = strip_change_blocks(response)

        if explanation:
            print(f"\n{C.BOLD}OpenClaw:{C.RESET} {explanation}\n")

        if not changes:
            history.append({"role": "user",      "content": user_input})
            history.append({"role": "assistant",  "content": response})
            continue

        # ── Show diffs + accept/reject ─────────────────────────────────────
        print(f"{C.BOLD}{C.YELLOW}Proposed changes  ({len(changes)} file(s)):{C.RESET}\n")

        to_apply = []
        quit_all = False

        for action, filepath, new_content in changes:
            abs_path    = cwd / filepath
            old_content = abs_path.read_text(encoding="utf-8") if abs_path.exists() else ""
            tag         = f"{C.GREEN}[NEW]{C.RESET}" if action == "CREATE" else f"{C.YELLOW}[MODIFY]{C.RESET}"

            print(f"  {tag} {C.BOLD}{filepath}{C.RESET}")

            if old_content == new_content:
                print(f"  {C.DIM}(no actual changes){C.RESET}\n")
                continue

            diff = colored_diff(old_content, new_content, filepath)
            print(diff)

            decision = ask_yn(filepath)
            print()
            if decision is None:     # /q
                quit_all = True
                break
            if decision:
                to_apply.append((abs_path, new_content, filepath))

        if to_apply:
            for abs_path, content, label in to_apply:
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                abs_path.write_text(content, encoding="utf-8")
                print(f"  {C.GREEN}✓{C.RESET} {label}")
            print(f"\n{C.GREEN}Applied {len(to_apply)} change(s).{C.RESET}\n")
        elif not quit_all:
            print(f"{C.DIM}No changes applied.{C.RESET}\n")

        history.append({"role": "user",     "content": user_input})
        history.append({"role": "assistant", "content": response})

        if quit_all:
            break


def main() -> None:
    asyncio.run(repl())


if __name__ == "__main__":
    main()
