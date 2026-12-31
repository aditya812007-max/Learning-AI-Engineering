"""Conversation (PRD requirement 8): rewrite follow-ups into standalone queries

using recent turns, so "what about its time complexity?" retrieves without
restating the topic.
"""

from __future__ import annotations

from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL

REWRITE_PROMPT = (
    "You rewrite follow-up questions into standalone retrieval queries. "
    "Given the conversation history and a follow-up, output ONLY the "
    "standalone question. Keep all entities (DSA concepts, video titles) "
    "mentioned; do not answer anything."
)

REWRITE_USER_TEMPLATE = (
    "Conversation history (recent turns):\n{history}\n\n"
    "Follow-up question: {follow_up}\n\n"
    "Standalone question:"
)


class QueryRewriter:
    def __init__(self) -> None:
        self.client = Groq(api_key=GROQ_API_KEY)

    def rewrite(self, follow_up: str, recent_turns: list[dict]) -> str:
        history = "\n".join(f"{t.get('role', '?')}: {t.get('content', '')}"
                            for t in recent_turns[-6:]) or "(none)"
        prompt = REWRITE_USER_TEMPLATE.format(history=history, follow_up=follow_up)
        resp = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": REWRITE_PROMPT + "\n\n" + prompt}],
            temperature=0.0,
        )
        return (resp.choices[0].message.content or follow_up).strip()
