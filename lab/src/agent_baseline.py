from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    _ADDITIVE_FIELDS,
    _is_question,
    _merge_unique_items,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _requested_profile_fields(question: str) -> list[str]:
    """Identify which profile fields a recall question is asking for."""

    q = normalize_text(question).casefold()
    requested: list[str] = []

    if any(k in q for k in ("tên", "là ai", "mô tả ngắn", "tóm tắt")):
        requested.append("name")
    if any(k in q for k in ("ở đâu", "nơi ở", "đang ở", "còn ở", "sống ở", "đang sống", "nơi mình", "địa điểm")):
        requested.append("location")
    if any(k in q for k in ("nghề", "công việc", "làm gì")):
        requested.append("profession")
    if any(k in q for k in ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào")):
        requested.append("response_style")
    if any(k in q for k in ("quan tâm", "sở thích kỹ thuật", "chủ đề kỹ thuật")):
        requested.append("interests")
    if any(k in q for k in ("đồ uống", "thức uống", "uống gì")):
        requested.append("favorite_drink")
    if any(k in q for k in ("món ăn", "ăn gì")):
        requested.append("favorite_food")
    if any(k in q for k in ("nuôi con gì", "thú cưng", "nuôi gì")):
        requested.append("pet")

    return requested


class BaselineAgent:
    """Agent A (Baseline): within-session thread memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Offline-first core; live mode is optional bonus.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return deterministic offline response (or live if configured) with token accounting."""

        _ = user_id  # Baseline intentionally does not persist or share memory by user_id.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _facts_in_session(self, session: SessionState) -> dict[str, str]:
        """Extract facts strictly from prior user turns in THIS single thread."""

        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(
                msg.get("content", ""),
                confidence_threshold=self.config.confidence_threshold,
            )
            for key, value in updates.items():
                if key in _ADDITIVE_FIELDS and key in facts:
                    facts[key] = _merge_unique_items(facts[key], value)
                else:
                    facts[key] = value
        return facts

    def _generate_offline_reply(self, session: SessionState, message: str) -> str:
        requested = _requested_profile_fields(message)
        if _is_question(message) or requested:
            facts = self._facts_in_session(session)
            target_keys = requested if requested else list(facts.keys())
            found = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in target_keys if k in facts]
            if found:
                return "Trong phiên này mình nhớ: " + "; ".join(found) + "."
            return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."

        return "Mình đã ghi nhận trong phiên hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic within-session offline path without persistent storage."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline re-processes the full thread history (including current user message once).
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        response_text = self._generate_offline_reply(session, message)
        session.messages.append({"role": "assistant", "content": response_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional bonus hook for live LangChain agent."""

        model = build_chat_model(self.config.model)
        return model
