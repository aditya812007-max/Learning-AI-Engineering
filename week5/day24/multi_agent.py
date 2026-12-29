"""Multi-agent system.

Three ask functions, each with its own system-prompt role:
- ask_manager LLM — decides which helper LLM to use.
- ask_search LLM — web search with the Tavily search tool.
- ask_math LLM — calculation with the calculator tool.

The manager LLM keeps track of helper responses in notes.markdown.
Returns the final answer plus aggregate token usage across all LLM calls.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from groq import Groq, BadRequestError

from tools import GROQ_API_KEY, calculate, tavily_search

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_MANAGER_ROUNDS = 5
NOTES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.markdown")

MANAGER_PROMPT = """You are the manager LLM of a multi-agent system.
You have two helpers:
- search: searches the web for current information (Tavily).
- math: evaluates arithmetic expressions (calculator).

Decide which helper to use for the user's query, or answer directly if no tool
is needed. Reply with exactly one JSON object and nothing else:
{"helper": "search" | "math" | "none", "query": "<the sub-query for the chosen helper>"}
If helper is "none", set query to your final answer to the user.
"""

SEARCH_PROMPT = """You are the search assistant. You have one tool: web_search(query).
Use it to search the web for current information, then answer the user's
sub-query concisely. Call web_search as many times as needed, then give the
final answer.
"""

MATH_PROMPT = """You are the math assistant. You have one tool: calculate(expression).
Use it to evaluate arithmetic expressions, then answer the user's sub-query
concisely. Call calculate as many times as needed, then give the final answer.
"""


class ToolResult:
    """Outcome of one agent run: answer, tokens consumed, tool-call attempts."""

    def __init__(self, answer: str, tokens: int, attempts: int) -> None:
        self.answer = answer
        self.tokens = tokens
        self.attempts = attempts


class AgentRun:
    """Accumulates token usage and tool-call attempts across an agent run."""

    def __init__(self) -> None:
        self.tokens = 0
        self.attempts = 0

    def add_usage(self, usage) -> None:
        if usage:
            self.tokens += getattr(usage, "total_tokens", 0) or 0

    def add_attempts(self, n: int = 1) -> None:
        self.attempts += n


def _build_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for current information on a topic.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query."}
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a single arithmetic expression.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Arithmetic expression to evaluate."
                        }
                    },
                    "required": ["expression"],
                },
            },
        },
    ]


def _execute_tool(name: str, arguments: dict) -> str:
    if name == "web_search":
        return tavily_search(arguments.get("query", ""))
    if name == "calculate":
        return calculate(arguments.get("expression", ""))
    return f"Error: unknown tool {name}"


def _parse_arguments(raw: str) -> dict:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def _append_note(text: str) -> None:
    with open(NOTES_PATH, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def _reset_notes() -> None:
    with open(NOTES_PATH, "w", encoding="utf-8") as fh:
        fh.write("# Multi-agent session notes\n\n")


def _run_helper_with_tools(
    client: Groq,
    system_prompt: str,
    user_query: str,
    run: AgentRun,
    tool_name_filter: Optional[str] = None,
) -> str:
    """Run one helper LLM that may call its tool repeatedly until it answers."""
    tools = _build_tools()
    if tool_name_filter:
        tools = [t for t in tools if t["function"]["name"] == tool_name_filter]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    while True:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        run.add_usage(completion.usage)
        run.add_attempts(1)

        message = completion.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []

        if not tool_calls:
            final = message.content or ""
            messages.append({"role": "assistant", "content": final})
            return final

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": call.type,
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            }
        )
        for call in tool_calls:
            arguments = _parse_arguments(call.function.arguments)
            result = _execute_tool(call.function.name, arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": result,
                }
            )


def _parse_manager_decision(text: str) -> tuple[str, str]:
    """Parse the manager's routing decision from JSON text.

    Handles both the expected format {"helper":..., "query":...} and the
    tool-call format some models emit {"name":..., "arguments":...}.
    Returns (helper, payload).
    """
    try:
        decision = json.loads(text)
    except json.JSONDecodeError:
        return "none", text

    helper = decision.get("helper", decision.get("name", "none"))
    if helper == "none":
        payload = decision.get("query", "") or text
    else:
        args = decision.get("query", decision.get("arguments", {}))
        if isinstance(args, dict):
            payload = args.get("query", str(args))
        elif isinstance(args, str):
            # arguments may be a double-encoded JSON string, e.g. "{\"query\": \"...\"}"
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    payload = parsed.get("query", str(parsed))
                else:
                    payload = str(parsed)
            except json.JSONDecodeError:
                payload = args
        else:
            payload = args
    return helper, str(payload)


def ask_manager(query: str, run: AgentRun, client: Groq) -> tuple[str, str]:
    """Ask the manager which helper to use.

    Returns (helper, payload) where helper is "search"/"math"/"none" and
    payload is the sub-query or the final answer.

    Some models (e.g. gpt-oss-*) hallucinate tool calls even when no tools
    are offered. Groq rejects those with 400 but includes the model output
    in `failed_generation`; we recover the routing decision from it.
    """
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": MANAGER_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=0,
        )
        run.add_usage(completion.usage)
        run.add_attempts(1)
        content = completion.choices[0].message.content or ""
    except BadRequestError as exc:
        body = getattr(exc, "body", None) or {}
        error_info = body.get("error", {})
        failed = error_info.get("failed_generation", "")
        run.add_attempts(1)
        if not failed:
            raise
        return _parse_manager_decision(failed)

    return _parse_manager_decision(content)


def ask_search(query: str, run: AgentRun, client: Groq) -> str:
    """Ask the search helper LLM to answer ``query`` using web search."""
    return _run_helper_with_tools(client, SEARCH_PROMPT, query, run, "web_search")


def ask_math(query: str, run: AgentRun, client: Groq) -> str:
    """Ask the math helper LLM to answer ``query`` using the calculator."""
    return _run_helper_with_tools(client, MATH_PROMPT, query, run, "calculate")


def run_multi_agent(query: str) -> ToolResult:
    """Run the full multi-agent system on ``query``.

    The manager decides which helper to call, logs each helper response to
    notes.markdown, and produces a final answer. Returns answer + tokens.
    """
    _reset_notes()
    client = Groq(api_key=GROQ_API_KEY)
    run = AgentRun()

    _append_note(f"## User query\n{query}\n")

    current_query = query
    final_answer = ""

    for _round in range(MAX_MANAGER_ROUNDS):
        helper, payload = ask_manager(current_query, run, client)

        if helper == "none":
            final_answer = payload
            _append_note(f"## Manager decision (round {_round + 1})\nAnswer directly.\n")
            _append_note(f"### Manager final answer\n{payload}\n")
            break

        if helper == "search":
            _append_note(f"## Manager decision (round {_round + 1})\nHelper: search\nQuery: {payload}\n")
            answer = ask_search(payload, run, client)
            _append_note(f"### Search helper response\n{answer}\n")
            current_query = (
                f"The search helper answered: {answer}\n"
                f"Original user query: {query}\n"
                f"Decide whether to call another helper or give the final answer."
            )
        elif helper == "math":
            _append_note(f"## Manager decision (round {_round + 1})\nHelper: math\nQuery: {payload}\n")
            answer = ask_math(payload, run, client)
            _append_note(f"### Math helper response\n{answer}\n")
            current_query = (
                f"The math helper answered: {answer}\n"
                f"Original user query: {query}\n"
                f"Decide whether to call another helper or give the final answer."
            )
        else:
            _append_note(f"## Manager decision (round {_round + 1})\nUnknown helper: {helper}\n")
            final_answer = payload
            break
    else:
        # Manager rounds exhausted: give best-effort final answer.
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": MANAGER_PROMPT},
                {"role": "user", "content": current_query},
            ],
            temperature=0,
        )
        run.add_usage(completion.usage)
        run.add_attempts(1)
        final_answer = completion.choices[0].message.content or ""
        _append_note("## Manager final answer (rounds exhausted)\n")
        _append_note(f"{final_answer}\n")

    return ToolResult(answer=final_answer, tokens=run.tokens, attempts=run.attempts)
