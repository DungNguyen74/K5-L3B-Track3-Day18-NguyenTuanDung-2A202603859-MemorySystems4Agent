from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig inside `tmp_path` with low compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence edit, persistence, isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")

    # Reading an unseen user returns empty string and size 0.
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    # Write and read back accurately.
    initial = "# User Profile\n\n- Tên: Thu Hà\n- Nơi ở hiện tại: Cần Thơ và Cần Thơ\n"
    written_path = store.write_text("alice", initial)
    store.write_text("bob", "# User Profile\n\n- Tên: Quang Huy\n")
    assert written_path == store.path_for("alice")
    assert store.read_text("alice") == initial

    # Edit replaces only the FIRST occurrence and updates byte size.
    assert store.edit_text("alice", "Cần Thơ", "Đà Lạt") is True
    updated = store.read_text("alice")
    assert "Đà Lạt và Cần Thơ" in updated
    assert store.file_size("alice") == len(updated.encode("utf-8"))

    # Editing a missing string returns False and leaves content unchanged.
    assert store.edit_text("alice", "không có trong file", "X") is False
    assert store.read_text("alice") == updated

    # Persistence across new store instance + user isolation.
    reloaded = UserProfileStore(tmp_path / "profiles")
    assert reloaded.read_text("alice") == updated
    assert "Quang Huy" in reloaded.read_text("bob")
    assert "Đà Lạt" not in reloaded.read_text("bob")

    # Path traversal is rejected.
    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, preserve earlier facts, and isolate threads."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread_long", "user", "Mình tên là Gia Bảo.")
    for idx in range(12):
        filler = ("Tài liệu thiết kế hệ thống phân tán và ghi chú vận hành dài. " * 8) + f"#{idx}"
        manager.append("thread_long", "user", filler)
    manager.append("thread_long", "user", "Tin nhắn gần nhất áp chót.")
    manager.append("thread_long", "assistant", "Tin nhắn gần nhất cuối cùng.")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "gia bảo" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất áp chót."},
        {"role": "assistant", "content": "Tin nhắn gần nhất cuối cùng."},
    ]

    # Independent thread does not share messages or compaction counts.
    manager.append("thread_short", "user", "Xin chào ngắn gọn.")
    assert manager.compaction_count("thread_short") == 0
    assert manager.context("thread_short")["messages"] == [
        {"role": "user", "content": "Xin chào ngắn gọn."}
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across fresh threads and restarted instances while Baseline forgets."""

    cfg_base = make_config(tmp_path / "baseline")
    cfg_adv = make_config(tmp_path / "advanced")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    intro = "Mình tên là Minh Thư. Mình đang sống ở Quy Nhơn và làm data scientist."
    baseline.reply("thu", "session_1", intro)
    advanced.reply("thu", "session_1", intro)

    # Baseline remembers within the same thread, but forgets in a brand-new thread.
    base_same = _norm(baseline.reply("thu", "session_1", "Mình tên gì và đang ở đâu?")["response"])
    base_new = _norm(baseline.reply("thu", "session_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "minh thư" in base_same and "quy nhơn" in base_same
    assert "minh thư" not in base_new and "quy nhơn" not in base_new
    assert baseline.memory_file_size("thu") == 0

    # Advanced persists to User.md and recalls even after a full instance restart on a new thread.
    assert advanced.memory_file_size("thu") > 0
    restarted = AdvancedAgent(cfg_adv, force_offline=True)
    adv_new = _norm(
        restarted.reply("thu", "session_2", "Mình tên gì, đang sống ở đâu và làm nghề gì?")["response"]
    )
    assert "minh thư" in adv_new
    assert "quy nhơn" in adv_new
    assert "data scientist" in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare Baseline vs Advanced prompt tokens processed on a long multi-turn thread."""

    cfg_base = make_config(tmp_path / "baseline")
    cfg_adv = make_config(tmp_path / "advanced")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    for idx in range(28):
        text = ("Bối cảnh dự án thực tế về giám sát latency và chi phí token hệ thống. " * 8) + f"turn-{idx}"
        baseline.reply("ops_user", "long_thread", text)
        advanced.reply("ops_user", "long_thread", text)

    base_prompt = baseline.prompt_token_usage("long_thread")
    adv_prompt = advanced.prompt_token_usage("long_thread")

    assert baseline.compaction_count("long_thread") == 0
    assert advanced.compaction_count("long_thread") > 0
    assert 0 < adv_prompt < base_prompt
    assert baseline.token_usage("long_thread") > 0
    assert advanced.token_usage("long_thread") > 0


def test_out_of_dataset_correction_noise_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Out-of-dataset test: corrections, travel/joke noise, and two users sharing one thread_id."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User 1 learns, corrects location & job, then encounters noise and questions.
    agent.reply("u_yen", "shared_t", "Mình tên là Hải Yến. Mình đang sống ở Cần Thơ và làm data analyst.")
    agent.reply("u_yen", "shared_t", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.")
    agent.reply("u_yen", "shared_t", "Mình không còn làm data analyst nữa, giờ chuyển sang AI researcher.")
    agent.reply("u_yen", "shared_t", "Singapore chỉ là nơi đi công tác, mình không sống ở đó.")
    agent.reply("u_yen", "shared_t", "Scrum master chỉ là câu đùa, nghề của mình vẫn là AI researcher.")
    agent.reply("u_yen", "shared_t", "Mình có sống ở Cần Thơ không?")

    # User 2 writes into the SAME public thread_id name; must remain strictly isolated from User 1.
    agent.reply("u_nam", "shared_t", "Mình tên là Hoàng Nam. Mình đang sống ở Hải Phòng và làm giáo viên.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans_yen = _norm(restarted.reply("u_yen", "fresh_yen", "Tên mình, nơi mình đang sống và nghề hiện tại là gì?")["response"])
    ans_nam = _norm(restarted.reply("u_nam", "fresh_nam", "Tên mình, nơi mình đang sống và nghề hiện tại là gì?")["response"])

    assert "hải yến" in ans_yen and "đà lạt" in ans_yen and "ai researcher" in ans_yen
    assert "cần thơ" not in ans_yen and "singapore" not in ans_yen and "scrum master" not in ans_yen
    assert "data analyst" not in ans_yen and "hoàng nam" not in ans_yen and "hải phòng" not in ans_yen

    assert "hoàng nam" in ans_nam and "hải phòng" in ans_nam and "giáo viên" in ans_nam
    assert "hải yến" not in ans_nam and "đà lạt" not in ans_nam


def test_bonus_b1_confidence_threshold_gates_profile_writes(tmp_path: Path) -> None:
    """Bonus B1: verify confidence_threshold blocks speculative low-confidence updates while keeping certain facts."""

    uncertain_msg = "Có thể mình sẽ chuyển sang sống ở Hà Nội. Hình như mình thích uống trà đào."
    certain_msg = "Mình đang sống ở Nha Trang. Đồ uống yêu thích là matcha latte."

    scored_uncertain = extract_profile_updates_with_confidence(uncertain_msg)
    assert "location" in scored_uncertain and scored_uncertain["location"][1] < 0.7
    assert extract_profile_updates(uncertain_msg, confidence_threshold=0.7) == {}
    assert "location" in extract_profile_updates(uncertain_msg, confidence_threshold=0.3)

    # End-to-end comparison with strict (0.7) vs permissive (0.3) threshold in AdvancedAgent.
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.3)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)

    strict_agent.reply("u1", "t1", certain_msg)
    strict_agent.reply("u1", "t1", uncertain_msg)
    permissive_agent.reply("u1", "t1", certain_msg)
    permissive_agent.reply("u1", "t1", uncertain_msg)

    strict_ans = _norm(strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu và đồ uống yêu thích là gì?")["response"])
    permissive_ans = _norm(permissive_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu và đồ uống yêu thích là gì?")["response"])

    assert "nha trang" in strict_ans and "matcha latte" in strict_ans
    assert "hà nội" not in strict_ans
    assert "hà nội" in permissive_ans


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: deterministic step-based memory decay expires stale unprotected facts and preserves refreshed/protected ones."""

    cfg = make_config(tmp_path)
    store = UserProfileStore(cfg.state_dir / "profiles")

    # Step 1: record identity, location, and favorite drink.
    store.upsert_facts("u_decay", {"name": "Khánh Linh", "location": "Vinh", "favorite_drink": "trà sữa"}, step=1)
    # Step 5: refresh location, leave favorite_drink untouched.
    store.upsert_facts("u_decay", {"location": "Vinh"}, step=5)

    # Step 8 with max_age=5: favorite_drink age=7 (>5) expires; name is protected; location age=3 (<=5) survives.
    expired = store.apply_decay("u_decay", current_step=8, max_age=5, protected_fields={"name"})
    assert expired == ["favorite_drink"]

    # Restarted AdvancedAgent reflects decayed User.md cleanly.
    agent = AdvancedAgent(cfg, force_offline=True)
    ans_core = _norm(agent.reply("u_decay", "fresh_1", "Mình tên gì và đang ở đâu?")["response"])
    ans_drink = _norm(agent.reply("u_decay", "fresh_2", "Đồ uống yêu thích của mình là gì?")["response"])
    assert "khánh linh" in ans_core and "vinh" in ans_core
    assert "trà sữa" not in ans_drink
