"""Shared tools used by both the single-agent and multi-agent systems.

- tavily_search(query): web search via the Tavily API (key from env var TAVILY).
- calculate(expression): safe arithmetic evaluator (no eval of arbitrary code).
"""

from __future__ import annotations

import math
import os
import re

import requests


def _load_env(dotenv_path: str) -> None:
    """Minimal .env loader: KEY=VALUE lines, no exports, strip surrounding quotes."""
    if not os.path.exists(dotenv_path):
        return
    with open(dotenv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# Load keys from the repo-root .env (read-only).
repo_root_env = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env")
)
_load_env(repo_root_env)

TAVILY_API_KEY = os.getenv("TAVILY") or os.getenv("TAVILY_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def tavily_search(query: str) -> str:
    """Run a Tavily web search and return a compact text summary of results."""
    if not TAVILY_API_KEY:
        return "Error: TAVILY API key not found in environment."

    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "search_depth": "basic",
        "include_answer": True,
        "max_results": 3,
    }
    try:
        response = requests.post(TAVILY_SEARCH_URL, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:  # pragma: no cover - network
        return f"Error: Tavily search failed: {exc}"

    answer = data.get("answer")
    results = data.get("results", [])

    lines: list[str] = []
    if answer:
        lines.append(f"Answer: {answer}")
    for item in results[:5]:
        title = item.get("title", "")
        content = item.get("content", "")
        # Truncate content to keep the search payload small enough for the
        # Groq free-tier token-per-minute limit.
        content = content[:400] + ("…" if len(content) > 400 else "")
        url = item.get("url", "")
        lines.append(f"- {title}: {content} ({url})")

    if not lines:
        return "No results found."
    return "\n".join(lines)


# Whitelist for the safe arithmetic evaluator.
_ALLOWED_NAMES = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_")
}
_ALLOWED_NAMES.update({"abs": abs, "round": round, "min": min, "max": max})

_TOKEN_RE = re.compile(
    r"(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*|[\+\-\*/\^%\(\)\,])"
)


def _tokenize(expression: str) -> list[str]:
    expr = expression.replace(" ", "")
    tokens = _TOKEN_RE.findall(expr)
    if "".join(tokens) != expr:
        raise ValueError(f"Invalid characters in expression: {expression!r}")
    return tokens


def _parse(tokens: list[str], pos: int = 0):
    """Recursive-descent parser for arithmetic expressions."""
    node, pos = _parse_addsub(tokens, pos)
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing tokens: {tokens[pos:]}")
    return node


def _parse_addsub(tokens, pos):
    node, pos = _parse_muldiv(tokens, pos)
    while pos < len(tokens) and tokens[pos] in ("+", "-"):
        op = tokens[pos]
        right, pos = _parse_muldiv(tokens, pos + 1)
        node = (op, node, right)
    return node, pos


def _parse_muldiv(tokens, pos):
    node, pos = _parse_power(tokens, pos)
    while pos < len(tokens) and tokens[pos] in ("*", "/", "%"):
        op = tokens[pos]
        right, pos = _parse_power(tokens, pos + 1)
        node = (op, node, right)
    return node, pos


def _parse_power(tokens, pos):
    node, pos = _parse_atom(tokens, pos)
    if pos < len(tokens) and tokens[pos] == "^":
        right, pos = _parse_atom(tokens, pos + 1)
        node = ("^", node, right)
    return node, pos


def _parse_atom(tokens, pos):
    if pos >= len(tokens):
        raise ValueError("Unexpected end of expression")
    token = tokens[pos]
    if token == "(":
        node, pos = _parse(tokens, pos + 1)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise ValueError("Missing closing parenthesis")
        return node, pos + 1
    if re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", token):
        return float(token), pos + 1
    if token in _ALLOWED_NAMES:
        # Function call: name ( args )
        if pos + 1 < len(tokens) and tokens[pos + 1] == "(":
            arg, pos = _parse(tokens, pos + 2)
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            return ("call", token, arg), pos + 1
        return ("name", token), pos + 1
    raise ValueError(f"Unexpected token: {token!r}")


def _evaluate(node) -> float:
    if isinstance(node, float):
        return node
    kind = node[0]
    if kind == "name":
        name = node[1]
        if name not in _ALLOWED_NAMES:
            raise ValueError(f"Unknown name: {name}")
        return _ALLOWED_NAMES[name]
    if kind == "call":
        _, name, arg = node
        func = _ALLOWED_NAMES.get(name)
        if func is None or not callable(func):
            raise ValueError(f"Not a callable function: {name}")
        return float(func(_evaluate(arg)))
    op = node[0]
    left = node[1]
    right = node[2]
    lv = _evaluate(left)
    rv = _evaluate(right)
    if op == "+":
        return lv + rv
    if op == "-":
        return lv - rv
    if op == "*":
        return lv * rv
    if op == "/":
        if rv == 0:
            raise ValueError("Division by zero")
        return lv / rv
    if op == "%":
        return lv % rv
    if op == "^":
        return lv ** rv
    raise ValueError(f"Unknown operator: {op}")


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression and return the result as text."""
    try:
        tokens = _tokenize(expression)
        tree = _parse(tokens)
        result = _evaluate(tree)
    except Exception as exc:  # noqa: BLE001 - surface parse errors to the agent
        return f"Error: {exc}"
    return str(result)
