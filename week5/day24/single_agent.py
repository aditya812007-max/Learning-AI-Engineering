"""Single-agent system.

One Groq LLM with two tools (Tavily web search, calculator). A single
``ask_llm`` function lets the LLM decide which tool to call for a query.
Tool calls are limited to five attempts total. Returns the final answer
plus the aggregate token usage across all LLM calls.
"""

from __future__ import annotations

import os
from typing import Optional

from groq import Groq

from tools import GROQ_API_KEY, calculate, tavily_search

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_TOOL_ATTEMPTS = 5

SYSTEM_PROMPT = """You are a helpful assistant with access to two tools:
1. web_search(query) — search the web for current information.
2. calculate(expression) — evaluate an arithmetic expression.

Decide which tool (if any) to call for the user's query. You may call tools
multiple times if needed, but stop after you have enough information to
answer. When you have the answer, give it directly without calling more tools.
"""


class ToolResult:
    """Outcome of one tool-call turn."""

    def __init__(self, answer: str, tokens: int, attempts: int) -> None:
        self.answer = answer
        self.tokens = tokens
        self.attempts = attempts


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
                        "query": {
                            "type": "string",
                            "description": "The search query.",
                        }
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
                            "description": "Arithmetic expression to evaluate.",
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


def ask_llm(query: str) -> ToolResult:
    """Run the single-agent loop on ``query``.

    The LLM decides which tool to call each turn. Stops when the LLM produces
    a final answer (no tool call) or after MAX_TOOL_ATTEMPTS tool calls.
    """
    client = Groq(api_key=GROQ_API_KEY)
    tools = _build_tools()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    total_tokens = 0
    attempts = 0

    while attempts < MAX_TOOL_ATTEMPTS:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        attempts += 1  # Count every LLM API call
        choice = completion.choices[0]
        usage = completion.usage
        if usage:
            total_tokens += getattr(usage, "total_tokens", 0) or 0

        message = choice.message
        tool_calls = getattr(message, "tool_calls", None) or []

        if not tool_calls:
            # LLM gave a final answer.
            final = message.content or ""
            messages.append({"role": "assistant", "content": final})
            return ToolResult(answer=final, tokens=total_tokens, attempts=attempts)

        # Execute the requested tool(s) and feed results back.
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

    # Exhausted attempts: ask once more without tools for a best-effort answer.
    # System message must come first in the conversation.
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You have reached the tool-call limit. Give the best answer you can now.",
            }
        ]
        + messages,
        temperature=0,
    )
    attempts += 1  # Count every LLM API call
    usage = completion.usage
    if usage:
        total_tokens += getattr(usage, "total_tokens", 0) or 0
    final = completion.choices[0].message.content or ""
    return ToolResult(answer=final, tokens=total_tokens, attempts=attempts)


def _parse_arguments(raw: str) -> dict:
    import json

    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}
