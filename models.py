#!/usr/bin/env python3
"""Manage LLM priority order in .env — add, remove, move, list models."""

import json
import re
import sys
from pathlib import Path

ENV_FILE = Path(__file__).parent / ".env"
CONFIG_PATTERN = re.compile(r"(LLM_CONFIG=')(.*?)(')", re.DOTALL)


def read_config() -> list:
    text = ENV_FILE.read_text()
    m = CONFIG_PATTERN.search(text)
    if not m:
        sys.exit("LLM_CONFIG not found in .env")
    return json.loads(m.group(2))


def write_config(clients: list) -> None:
    text = ENV_FILE.read_text()
    pretty = json.dumps(clients, indent=2)
    new_text = CONFIG_PATTERN.sub(r"\g<1>" + pretty + r"\g<3>", text)
    ENV_FILE.write_text(new_text)


def model_label(c: dict) -> str:
    return f"[{c['type']}] {c['model']}"


def cmd_list(clients):
    print("Current LLM priority order:")
    for i, c in enumerate(clients, 1):
        print(f"  {i}. {model_label(c)}")


def cmd_add(clients, args):
    """add <type> <model> [base_url|api_key]
    type: ollama | claude | openai
    Examples:
      python models.py add ollama llama3:latest
      python models.py add claude claude-opus-4-6
      python models.py add openai my-model http://localhost:8000/v1
    """
    if len(args) < 2:
        sys.exit("Usage: add <type> <model> [base_url_or_api_key]")
    typ, model = args[0], args[1]
    extra = args[2] if len(args) > 2 else None

    if typ == "ollama":
        entry = {"type": "ollama", "model": model,
                 "base_url": extra or "http://localhost:11434"}
    elif typ == "claude":
        entry = {"type": "claude", "model": model,
                 "api_key": extra or "${ANTHROPIC_API_KEY}"}
    elif typ == "openai":
        if not extra:
            sys.exit("openai type requires base_url as 3rd argument")
        entry = {"type": "openai", "model": model, "base_url": extra}
    else:
        sys.exit(f"Unknown type '{typ}'. Use: ollama | claude | openai")

    clients.append(entry)
    write_config(clients)
    print(f"Added {model_label(entry)} at position {len(clients)}.")


def cmd_remove(clients, args):
    """remove <number|model_name>"""
    if not args:
        sys.exit("Usage: remove <number | model_name>")
    key = args[0]
    if key.isdigit():
        idx = int(key) - 1
        if not (0 <= idx < len(clients)):
            sys.exit(f"No entry at position {key}")
        removed = clients.pop(idx)
    else:
        match = [i for i, c in enumerate(clients) if key in c["model"]]
        if not match:
            sys.exit(f"No model matching '{key}'")
        if len(match) > 1:
            sys.exit(f"Ambiguous: matches {[clients[i]['model'] for i in match]}. Use position number.")
        removed = clients.pop(match[0])
    write_config(clients)
    print(f"Removed {model_label(removed)}.")


def cmd_move(clients, args):
    """move <from_number> <to_number>  — reorder by position"""
    if len(args) < 2:
        sys.exit("Usage: move <from> <to>")
    frm, to = int(args[0]) - 1, int(args[1]) - 1
    if not (0 <= frm < len(clients) and 0 <= to < len(clients)):
        sys.exit("Position out of range")
    item = clients.pop(frm)
    clients.insert(to, item)
    write_config(clients)
    print(f"Moved {model_label(item)} to position {to + 1}.")
    cmd_list(clients)


def cmd_swap(clients, args):
    """swap <number> <number>"""
    if len(args) < 2:
        sys.exit("Usage: swap <pos1> <pos2>")
    a, b = int(args[0]) - 1, int(args[1]) - 1
    clients[a], clients[b] = clients[b], clients[a]
    write_config(clients)
    print(f"Swapped positions {a+1} and {b+1}.")
    cmd_list(clients)


COMMANDS = {
    "list": (cmd_list, False),
    "add":  (cmd_add,  True),
    "rm":   (cmd_remove, True),
    "mv":   (cmd_move,   True),
    "swap": (cmd_swap,   True),
}

HELP = """Usage: python models.py <command> [args]

Commands:
  list                          Show current priority order
  add <type> <model> [extra]    Append a model (type: ollama|claude|openai)
  rm  <number|name>             Remove by position or model name substring
  mv  <from> <to>               Move to a new position
  swap <pos1> <pos2>            Swap two positions

Examples:
  python models.py list
  python models.py add ollama llama3:latest
  python models.py add ollama minimax-m2.5:cloud
  python models.py add claude claude-opus-4-6
  python models.py rm 3
  python models.py rm llava
  python models.py mv 3 1
  python models.py swap 1 2
"""

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"Unknown command '{cmd}'\n{HELP}")
        sys.exit(1)

    clients = read_config()
    fn, needs_args = COMMANDS[cmd]
    if needs_args:
        fn(clients, sys.argv[2:])
    else:
        fn(clients)
