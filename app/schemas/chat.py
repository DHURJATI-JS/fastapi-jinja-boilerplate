"""Request/response schemas of the AI chat (``app/routers/ai.py``).

The browser sends the new message plus the recent conversation (``history``). History is
client-controlled, so it is bounded: each turn is clipped to ``TURN_MAX_CHARS`` and only
the newest turns that fit in ``HISTORY_MAX_CHARS`` are kept. Clipping (instead of
rejecting) means one long assistant reply cannot break every following request.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings

__all__ = ["HISTORY_MAX_CHARS", "TURN_MAX_CHARS", "ChatReply", "ChatRequest", "ChatTurn"]

TURN_MAX_CHARS = 8000
HISTORY_MAX_CHARS = 24000


class ChatTurn(BaseModel):
    """One earlier message of the conversation, sent back by the browser."""

    role: Literal["user", "assistant"]  # never "system": the client must not override LLM_SYSTEM_PROMPT
    content: str

    @field_validator("content")
    @classmethod
    def _clip(cls, value: str) -> str:
        """Cut the turn to ``TURN_MAX_CHARS`` (clipped, not rejected: see the module docstring)."""
        return value[:TURN_MAX_CHARS]


class ChatRequest(BaseModel):
    """Body of ``POST /ai/chat`` and ``POST /ai/chat/stream``: the new message plus recent history."""

    message: str = Field(min_length=1, max_length=4000)
    # More than 20 turns is rejected (422); app/static/js/app.js sends at most the last 10.
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)

    @field_validator("history")
    @classmethod
    def _keep_newest(cls, turns: list[ChatTurn]) -> list[ChatTurn]:
        """Keep the newest turns that fit in ``HISTORY_MAX_CHARS`` together; drop the older ones."""
        kept: list[ChatTurn] = []
        total = 0
        for turn in reversed(turns):  # newest first
            total += len(turn.content)
            if total > HISTORY_MAX_CHARS:
                break  # stop at the first turn that does not fit, so the kept history has no gaps
            kept.append(turn)
        return list(reversed(kept))

    def to_messages(self) -> list[dict[str, str]]:
        """OpenAI-style message list: system prompt + history + the new message (for app/routers/ai.py)."""
        system = get_settings().LLM_SYSTEM_PROMPT
        messages = [{"role": "system", "content": system}] if system else []
        messages += [turn.model_dump() for turn in self.history]
        messages.append({"role": "user", "content": self.message})
        return messages


class ChatReply(BaseModel):
    """Answer of ``POST /ai/chat``: the assistant's text and the configured model name."""

    reply: str
    model: str
