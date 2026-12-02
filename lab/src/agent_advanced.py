from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    PROFILE_FIELDS,
    UserProfileStore,
    _is_question,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _requested_fields(message: str) -> list[str]:
    """Identify which structured profile fields a recall/info question asks about."""

    q = normalize_text(message).casefold()
    fields: list[str] = []

    if any(k in q for k in ("tên", "là ai", "mô tả ngắn", "tóm tắt")):
        fields.append("name")
    if any(k in q for k in ("ở đâu", "nơi ở", "đang ở", "còn ở", "sống ở", "đang sống", "nơi mình", "địa điểm")):
        fields.append("location")
    if any(k in q for k in ("nghề", "công việc", "làm gì")):
        fields.append("profession")
    if any(k in q for k in ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào")):
        fields.append("response_style")
    if any(k in q for k in ("quan tâm", "sở thích kỹ thuật", "chủ đề kỹ thuật")):
        fields.append("interests")
    if any(k in q for k in ("đồ uống", "thức uống", "uống gì")):
        fields.append("favorite_drink")
    if any(k in q for k in ("món ăn", "ăn gì")):
        fields.append("favorite_food")
    if any(k in q for k in ("nuôi con gì", "thú cưng", "nuôi gì")):
        fields.append("pet")

    return fields


class AdvancedAgent:
    """Agent B (Advanced): within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self._user_steps: dict[str, int] = {}

        # Offline-first core; live mode is optional bonus.
        self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        """Scope compact memory threads by user_id so distinct users never collide."""

        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (or live path if enabled)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scope) for scope in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path combining all three memory layers."""

        scoped_thread = self._scope_thread(user_id, thread_id)

        # 1. Extract stable facts using configured confidence threshold (supports Bonus B1).
        updates = extract_profile_updates(
            message,
            confidence_threshold=self.config.confidence_threshold,
        )

        # 2. Persist updated facts into per-user `User.md` on disk.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message into compact memory (triggers compaction if over threshold).
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Measure prompt context load: User.md + compact summary + recent kept messages (once).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response from persisted profile + thread context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update per-thread counters.
        self.compact_memory.append(scoped_thread, "assistant", response_text)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "compactions": self.compaction_count(thread_id),
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate total context tokens for one turn: profile + summary + recent messages."""

        scoped_thread = self._scope_thread(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        assert isinstance(recent_messages, list)

        recent_tokens = sum(estimate_tokens(str(m.get("content", ""))) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in persisted `User.md` and compact context."""

        # Always read from disk so a restarted agent instance recalls persisted facts.
        facts = self.profile_store.read_facts(user_id)
        requested = _requested_fields(message)
        is_q = _is_question(message)

        if is_q or requested:
            target_keys = requested if requested else [k for k in PROFILE_FIELDS if k in facts]
            matched = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in target_keys if k in facts]
            if matched:
                return "Theo hồ sơ đã lưu: " + "; ".join(matched) + "."

            # Fallback to within-thread summary/recent context if fact is not in User.md.
            ctx = self.compact_memory.context(self._scope_thread(user_id, thread_id))
            summary = str(ctx.get("summary", "")).strip()
            if summary:
                return f"Từ tóm tắt phiên hiện tại: {summary}"
            return "Mình chưa có thông tin đó trong hồ sơ."

        if updates := extract_profile_updates(message, confidence_threshold=self.config.confidence_threshold):
            labels = [PROFILE_FIELDS.get(k, k) for k in updates]
            return "Đã cập nhật hồ sơ (" + ", ".join(labels) + ")."

        return "Đã ghi nhận thông tin."

    def _maybe_build_langchain_agent(self):
        """Optional bonus hook for live LangChain agent."""

        model = build_chat_model(self.config.model)
        return model
