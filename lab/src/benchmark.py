from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read benchmark conversations JSON from disk using UTF-8."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Score cross-session recall in {0.0, 0.5, 1.0} using NFC + casefold matching."""

    if not expected:
        return 0.0
    ans_norm = _norm(answer)
    matched = sum(1 for item in expected if _norm(str(item)) in ans_norm)
    if matched == len(expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic offline quality heuristic in [0.0, 5.0].

    Formula:
    - Empty answer -> 0.0
    - Fact coverage (0.0 - 3.5): 3.5 * (matched_expected / len(expected)) if expected else 0.0
    - Informativeness (0.0 - 1.0): 0.3 for explicit missing-info fallback, else 1.0 if >= 4 words
      (or 0.5 if shorter non-fallback)
    - Conciseness (0.0 - 0.5): 0.5 if 12 <= len(stripped) <= 400 else 0.25
    Clamped to [0.0, 5.0]. This is NOT a semantic LLM-as-a-judge evaluation.
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    ans_norm = _norm(cleaned)
    if expected:
        matched = sum(1 for item in expected if _norm(str(item)) in ans_norm)
        coverage_score = 3.5 * (matched / len(expected))
    else:
        coverage_score = 0.0

    fallback_markers = ("chưa có thông tin", "không biết", "không có thông tin")
    if any(marker in ans_norm for marker in fallback_markers):
        info_score = 0.3
    elif len(cleaned.split()) >= 4:
        info_score = 1.0
    else:
        info_score = 0.5

    conciseness_score = 0.5 if 12 <= len(cleaned) <= 400 else 0.25
    total = coverage_score + info_score + conciseness_score
    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations under the unified protocol."""

    _ = config
    users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in users:
            users.append(uid)

    initial_memory_bytes = sum(agent.memory_file_size(uid) for uid in users)

    tracked_threads: list[str] = []
    seen_threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    def _track(tid: str) -> None:
        if tid not in seen_threads:
            seen_threads.add(tid)
            tracked_threads.append(tid)

    for conv_idx, conv in enumerate(conversations):
        conv_id = str(conv.get("id") or f"conv-{conv_idx + 1}")
        user_id = str(conv["user_id"])
        train_thread = f"{conv_id}-train"
        _track(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{q_idx + 1}"
            _track(recall_thread)
            result = agent.reply(user_id, recall_thread, str(q_item["question"]))
            answer = str(result.get("response", "")) if isinstance(result, dict) else str(result)
            expected = list(q_item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    final_memory_bytes = sum(agent.memory_file_size(uid) for uid in users)
    total_agent_tokens = sum(agent.token_usage(tid) for tid in tracked_threads)
    total_prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in tracked_threads)
    total_compactions = sum(agent.compaction_count(tid) for tid in tracked_threads)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=final_memory_bytes - initial_memory_bytes,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table with all 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(
        table_data,
        headers=headers,
        tablefmt="github",
        floatfmt=("", "d", "d", ".2f", ".2f", "d", "d"),
    )


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="memory_lab_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced")

        baseline = BaselineAgent(baseline_cfg, force_offline=True)
        advanced = AdvancedAgent(advanced_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, advanced_cfg),
        ]

    header = (
        f"## {title}\n"
        f"Conversations: {len(conversations)} | Training turns: {total_turns} | Recall questions: {total_recalls}\n\n"
    )
    return header + format_rows(rows)


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks with isolated temporary state."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
