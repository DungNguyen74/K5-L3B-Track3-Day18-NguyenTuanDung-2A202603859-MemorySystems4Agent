from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {normalize_text(label).casefold(): key for key, label in PROFILE_FIELDS.items()}

# Các cụm tín hiệu thể hiện câu hỏi / yêu cầu nhắc lại (không lưu thành fact).
_QUESTION_CUES = (
    "nhắc lại",
    "bạn có biết",
    "bạn thử nhớ lại",
    "bạn có thể nhắc",
    "là gì",
    "ở đâu",
    "con gì",
    "nghề gì",
    "tên gì",
    "như thế nào",
    "thế nào",
    "phải không",
    "đúng không",
    "đâu mới là",
    "có sống ở",
    "còn ở",
)

# Các cụm tín hiệu độ tin cậy thấp (phục vụ bonus B1: confidence threshold).
_LOW_CONFIDENCE_CUES = (
    "có thể mình sẽ",
    "có lẽ mình",
    "hình như mình",
    "chắc là mình",
    "chắc mình sẽ",
    "chưa chắc",
    "đang cân nhắc",
    "dự định sẽ",
    "tính chuyển sang",
    "nghĩ tới chuyện",
    "hay là chuyển sang",
    "maybe",
    "probably",
    "might",
)

# Các cụm tín hiệu nhiễu / phủ định không được lưu thành fact thật.
_JOKE_NOISE_CUES = (
    "chỉ là câu đùa",
    "câu đùa",
    "đùa với",
    "nói đùa",
    "đùa thôi",
    "trêu thôi",
)

_LOCATION_NOISE_CUES = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "đi công tác",
    "không sống ở",
    "không phải nơi ở",
    "không còn ở",
    "đừng lấy",
    "như ví dụ cũ",
    "lúc đầu mình nói",
    "trước đó có nhắc",
)

_PROFESSION_NOISE_CUES = (
    "không còn làm",
    "không còn là",
    "đừng nói",
    "thông tin cũ",
    "nghề cũ",
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "cái",
    "gì",
    "thêm",
    "tốt",
    "đúng",
    "sai",
    "quen",
    "rõ",
    "nhiều",
    "ít",
    "hết",
    "xong",
    "chậm",
    "nhanh",
    "một",
    "nghiệp",
    "cũ",
    "mới",
    "của",
    "hiện",
)

_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

_ADDITIVE_FIELDS = {"response_style", "interests"}
_DEFAULT_CONFIDENCE_THRESHOLD = 0.7


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator shared by all agents and metrics.

    Returns 0 for empty/whitespace-only text and ceil(len(stripped) / 4) otherwise.
    """

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _sanitize_user_id(user_id: str) -> str:
    """Validate and map a user_id to a safe, collision-resistant directory name."""

    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    raw = normalize_text(user_id)
    if not raw:
        raise ValueError("user_id must not be empty")
    if any(bad in raw for bad in ("..", "/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe user_id: {user_id!r}")
    if raw.startswith(".") or raw.casefold() in _WINDOWS_RESERVED:
        raise ValueError(f"Unsafe user_id: {user_id!r}")

    if re.fullmatch(r"[A-Za-z0-9_-]+", raw):
        return raw

    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{slug}_{digest}"


def _parse_profile_markdown(content: str) -> dict[str, str]:
    """Parse structured `User.md` bullet entries into a key->value dict."""

    facts: dict[str, str] = {}
    for line in (content or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        body = stripped.lstrip("-").strip()
        if ":" not in body:
            continue
        raw_label, raw_value = body.split(":", 1)
        label_norm = normalize_text(raw_label.strip("*` ")).casefold()
        value = normalize_text(raw_value)
        if not value:
            continue
        key = _LABEL_TO_KEY.get(label_norm)
        if key:
            facts[key] = value
        elif label_norm in PROFILE_FIELDS:
            facts[label_norm] = value
    return facts


def _render_profile_markdown(facts: dict[str, str]) -> str:
    """Render structured profile facts into a clean, deterministic `User.md`."""

    lines = ["# User Profile", ""]
    for key, label in PROFILE_FIELDS.items():
        value = normalize_text(facts.get(key, ""))
        if value:
            lines.append(f"- {label}: {value}")
    for key, value in facts.items():
        if key not in PROFILE_FIELDS and normalize_text(value):
            lines.append(f"- {key}: {normalize_text(value)}")
    return "\n".join(lines).rstrip() + "\n"


def _merge_unique_items(existing: str, incoming: str) -> str:
    """Merge comma-separated traits/interests while preserving order and avoiding duplicates."""

    def _split_items(text: str) -> list[str]:
        parts = re.split(r"\s*,\s*|\s+và\s+", normalize_text(text))
        return [p.strip(" .;") for p in parts if p.strip(" .;")]

    merged: list[str] = []
    seen_cf: list[str] = []
    for item in _split_items(existing) + _split_items(incoming):
        cf = item.casefold()
        if any(cf == s or cf in s for s in seen_cf):
            continue
        # If the new item is more specific than an earlier one, replace the earlier one.
        replaced = False
        for idx, prev_cf in enumerate(seen_cf):
            if prev_cf in cf:
                merged[idx] = item
                seen_cf[idx] = cf
                replaced = True
                break
        if not replaced:
            merged.append(item)
            seen_cf.append(cf)
    return ", ".join(merged)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles with path containment."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_name = _sanitize_user_id(user_id)
        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / safe_name / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root: {user_id!r}")
        return self.root_dir / safe_name / "User.md"

    def _decay_meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "decay_meta.json"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        return _parse_profile_markdown(self.read_text(user_id))

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        step: int | None = None,
    ) -> Path | None:
        """Merge extracted updates into `User.md`, replacing corrected values cleanly."""

        cleaned_updates = {
            k: normalize_text(v)
            for k, v in updates.items()
            if isinstance(k, str) and isinstance(v, str) and normalize_text(v)
        }
        if not cleaned_updates:
            return None

        current_facts = self.read_facts(user_id)
        changed = False
        for key, new_val in cleaned_updates.items():
            old_val = current_facts.get(key, "")
            if key in _ADDITIVE_FIELDS and old_val:
                merged = _merge_unique_items(old_val, new_val)
                if merged != old_val:
                    current_facts[key] = merged
                    changed = True
            else:
                if new_val != old_val:
                    current_facts[key] = new_val
                    changed = True

        path = self.path_for(user_id)
        if changed or not path.exists():
            self.write_text(user_id, _render_profile_markdown(current_facts))

        if step is not None:
            meta_path = self._decay_meta_path(user_id)
            meta: dict[str, int] = {}
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in cleaned_updates:
                meta[key] = int(step)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return path

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        max_age: int,
        protected_fields: set[str] | None = None,
    ) -> list[str]:
        """Bonus B2: expire stale facts whose last-seen step exceeds `max_age`."""

        meta_path = self._decay_meta_path(user_id)
        if not meta_path.exists():
            return []
        meta: dict[str, int] = json.loads(meta_path.read_text(encoding="utf-8"))
        facts = self.read_facts(user_id)
        protected = protected_fields or set()
        expired: list[str] = []

        for key in list(facts.keys()):
            if key in protected:
                continue
            last_step = meta.get(key)
            if last_step is not None and (current_step - last_step) > max_age:
                del facts[key]
                meta.pop(key, None)
                expired.append(key)

        if expired:
            self.write_text(user_id, _render_profile_markdown(facts))
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return expired


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if "?" in s:
        return True
    cf = s.casefold()
    if any(cue in cf for cue in _QUESTION_CUES):
        # Allow declarative sentences that explicitly correct or instruct preferences
        # even if they contain a substring like "nhắc lại" in a conditional clause.
        if cf.startswith(("nếu bạn nhắc lại", "nếu nhắc lại", "nhắc lại lần cuối")):
            return False
        if "chỉ là câu đùa" in cf or "đính chính" in cf:
            return False
        return True
    return False


def _clause_confidence(clause: str) -> float:
    cf = clause.casefold()
    if any(cue in cf for cue in _LOW_CONFIDENCE_CUES):
        return 0.45
    return 0.9


def _split_clauses(sentence: str) -> list[str]:
    """Split a Vietnamese sentence into discourse clauses around contrast/punctuation markers."""

    # Split on contrast conjunctions while keeping the marker at the start of the second clause.
    parts = re.split(
        r"\s*(?:[;]|(?<!\d),(?!\d)|\b(?=chứ\s+không|nhưng|dù\s+trước\s+đó|thay\s+vì))\s*",
        sentence,
        flags=re.IGNORECASE,
    )
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _clean_captured_phrase(value: str, stop_words: tuple[str, ...]) -> str:
    cleaned = normalize_text(value).strip(" .,:;!?\"'()")
    if not cleaned:
        return ""
    if stop_words:
        pattern = r"\s+(?:" + "|".join(stop_words) + r")\b.*$"
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip(" .,:;!?\"'()")
    return normalize_text(cleaned)


def _extract_name(clause: str) -> str | None:
    patterns = (
        r"(?:mình|tôi|em)\s+tên\s+là\s+([^,.;!?]+)",
        r"tên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là|:)\s*([^,.;!?]+)",
        r"(?:^|:\s*)tên\s+là\s+([^,.;!?]+)",
        r"(?:^|:\s*)tên\s+([A-ZĐÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZĐÀ-Ỹ][\wÀ-ỹ]*){0,3})\b",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        candidate = _clean_captured_phrase(
            m.group(1),
            ("hiện", "đang", "và", "ở", "làm", "nghề", "nơi", "thích", "nhé", "nha", "ạ", "với"),
        )
        cf = candidate.casefold()
        if not candidate or len(candidate.split()) > 4:
            continue
        if cf in {"gì", "ai", "nào", "mới", "cũ", "đầy đủ", "người dùng"}:
            continue
        if any(w in cf for w in ("là gì", "nghề nghiệp", "nơi ở", "đồ uống", "món ăn", "style")):
            continue
        return candidate
    return None


def _extract_location(clause: str) -> str | None:
    cf = clause.casefold()
    if any(noise in cf for noise in _LOCATION_NOISE_CUES):
        return None
    if cf.startswith(("nếu ", "khi ", "ví dụ")):
        return None

    # Handle explicit update "từ <Old> sang <New>"
    update_match = re.search(
        r"(?:cập\s+nhật|chuyển)\s+(?:nơi\s+ở\s+)?(?:từ\s+[^,.;!?]+?\s+)?sang(?:\s+sống\s+ở|\s+ở)?\s+([^,.;!?]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if update_match:
        tail = update_match.group(1)
        known = find_known_locations(tail)
        if known:
            return known[0][0]
        # Avoid mistaking profession updates ("chuyển sang MLOps engineer") for locations.
        if re.search(r"(?:sống\s+ở|nơi\s+ở|thành\s+phố|tỉnh)", clause, flags=re.IGNORECASE):
            cand = _clean_captured_phrase(
                tail,
                ("vài", "để", "mỗi", "trong", "nhé", "nha", "ạ", "và", "còn", "nhưng", "chứ", "dù"),
            )
            if cand and len(cand.split()) <= 4:
                return cand

    residence_patterns = (
        r"(?:đang\s+)?sống\s+ở\s+([^,.;!?]+)",
        r"(?:hiện\s+(?:tại\s+)?(?:mình\s+)?(?:đang\s+)?|mình\s+(?:vẫn\s+|hiện\s+|đang\s+)?)ở\s+([^,.;!?]+)",
        r"đang\s+làm\s+việc\s+ở\s+([^,.;!?]+)",
        r"nơi\s+ở\s+hiện\s+tại(?:\s+của\s+mình)?\s*(?:là|:)\s*([^,.;!?]+)",
        r"chuyển\s+(?:đến|tới|về)\s+([^,.;!?]+)",
    )
    for pat in residence_patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        tail = m.group(1)
        known = find_known_locations(tail)
        if known:
            return known[0][0]
        # Allow arbitrary city/place names not in KNOWN_LOCATIONS when explicitly stated as residence.
        if any(cue in pat for cue in ("sống", "nơi\\s+ở", "chuyển")):
            cand = _clean_captured_phrase(
                tail,
                ("và", "để", "nhưng", "chứ", "dù", "trong", "vài", "mỗi", "nhé", "nha", "ạ", "cho"),
            )
            if cand and len(cand.split()) <= 4 and cand.casefold() not in {"đó", "đây", "nhà", "quán"}:
                return cand
    return None


def _extract_profession(clause: str) -> str | None:
    cf = clause.casefold()
    if any(noise in cf for noise in _JOKE_NOISE_CUES):
        return None
    if any(noise in cf for noise in _PROFESSION_NOISE_CUES):
        return None
    if cf.startswith(("nếu ", "ví dụ")):
        return None

    patterns = (
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại|\s+của\s+mình)?\s*(?:vẫn\s+là|hiện\s+là|là|:)\s*([^,.;!?]+)",
        r"(?:giờ|hiện\s+tại|mình)\s+(?:đã\s+)?chuyển\s+sang(?:\s+làm)?\s+([^,.;!?]+)",
        r"(?:mình|tôi|và)\s+(?:hiện\s+)?(?:đang\s+)?làm(?:\s+nghề)?\s+([^,.;!?]+)",
        r"(?:^|:\s*)nghề\s+([A-Za-zÀ-ỹ][\w\s/+-]{1,40})",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        raw_tail = m.group(1)
        # Skip if this "chuyển sang ..." is actually a location transition.
        if re.match(r"^(?:sống\s+ở|ở\s+)", raw_tail.strip(), flags=re.IGNORECASE):
            continue
        if find_known_locations(raw_tail) and "chuyển sang" in pat:
            continue
        cand = _clean_captured_phrase(
            raw_tail,
            ("cho", "tại", "ở", "nữa", "nhé", "nha", "ạ", "không", "và", "với", "vẫn", "để"),
        )
        if not cand or len(cand.split()) > 5:
            continue
        first_word = cand.split()[0].casefold()
        if first_word in _NON_PROFESSION_PREFIXES:
            continue
        if cand.casefold() in {"gì", "cũ", "mới", "hiện tại", "nơi ở"}:
            continue
        return cand
    return None


def _extract_response_style(sentence: str) -> str | None:
    cf = sentence.casefold()
    style_anchors = (
        "trả lời",
        "giải thích",
        "style",
        "cách trình bày",
        "bullet",
    )
    if not any(a in cf for a in style_anchors):
        return None
    if any(
        skip in cf
        for skip in (
            "hỏi lại về style",
            "thông tin ổn định gồm",
            "đồ uống yêu thích và style",
        )
    ):
        return None

    traits: list[str] = []
    # Capture bullet specification (e.g., "3 bullet ngắn" or "bullet ngắn")
    bullet_match = re.search(r"(\d+\s+bullet(?:\s+ngắn)?|bullet\s+ngắn)", sentence, flags=re.IGNORECASE)
    if bullet_match:
        traits.append(normalize_text(bullet_match.group(1)))
    if "ngắn gọn" in cf:
        traits.append("ngắn gọn")
    elif re.search(r"\b(?:gọn|ngắn)\b", cf) and not bullet_match:
        traits.append("ngắn gọn")
    if "rõ ý" in cf:
        traits.append("rõ ý")
    if "có cấu trúc" in cf:
        traits.append("có cấu trúc")
    if "ví dụ thực chiến" in cf:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in cf:
        traits.append("có ví dụ thực tế")
    if "trade-off" in cf:
        traits.append("so sánh trade-off")

    if traits:
        return _merge_unique_items("", ", ".join(traits))

    # Fallback for arbitrary custom style statements (e.g., "Mình muốn bạn trả lời chi tiết từng bước.")
    m = re.search(
        r"(?:muốn\s+(?:bạn\s+)?trả\s+lời|style\s+trả\s+lời(?:\s+mong\s+muốn)?\s*(?:là|:)|hãy\s+trả\s+lời)\s+([^,.;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if m:
        cand = _clean_captured_phrase(m.group(1), ("khi", "như", "nếu", "nhé", "nha", "ạ"))
        if cand and len(cand.split()) <= 8 and "gì" not in cand.casefold():
            return cand
    return None


def _extract_favorite_drink(clause: str) -> str | None:
    cf = clause.casefold()
    if any(skip in cf for skip in ("hỏi lại về đồ uống", "thông tin ổn định gồm")):
        return None
    patterns = (
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s*(?:là|:)\s*([^,.;!?]+)",
        r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:rất\s+)?(?:thích\s+uống|vẫn\s+uống|hay\s+uống)\s+([^,.;!?]+)",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        cand = _clean_captured_phrase(m.group(1), ("như", "nhưng", "mỗi", "vào", "để", "nhé", "nha", "ạ"))
        if cand and len(cand.split()) <= 6 and cand.casefold() not in {"gì", "nước"}:
            return cand
    return None


def _extract_favorite_food(clause: str) -> str | None:
    cf = clause.casefold()
    if "hỏi lại về" in cf:
        return None
    patterns = (
        r"món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+mình)?\s*(?:là|:)\s*([^,.;!?]+)",
        r"(?:mình|tôi)\s+(?:rất\s+)?thích\s+ăn\s+([^,.;!?]+)",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        cand = _clean_captured_phrase(m.group(1), ("nhưng", "và", "nhé", "nha", "ạ"))
        if cand and len(cand.split()) <= 6 and cand.casefold() != "gì":
            return cand
    return None


def _extract_pet(clause: str) -> str | None:
    patterns = (
        r"(?:mình|tôi)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^,.;!?]+)",
        r"thú\s+cưng(?:\s+của\s+mình)?\s*(?:là|:)\s*([^,.;!?]+)",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        cand = _clean_captured_phrase(m.group(1), ("nhưng", "vì", "và", "nhé", "nha", "ạ"))
        if cand and len(cand.split()) <= 6 and "gì" not in cand.casefold():
            return cand
    return None


def _extract_interests(clause: str) -> str | None:
    cf = clause.casefold()
    if any(skip in cf for skip in ("câu trả lời", "trả lời", "ví dụ", "nhưng", "không thích")):
        # Still allow explicit tech interest mentions like "mình thích Python, AI ứng dụng và ..."
        if not re.search(r"\b(?:python|ai|mlops|rag|agent|benchmark|rust|golang|java|typescript)\b", cf):
            return None

    patterns = (
        r"(?:đang\s+)?quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^,.;!?]+(?:,\s*[^.;!?]+)?)",
        r"mối\s+quan\s+tâm(?:\s+kỹ\s+thuật)?(?:\s+của\s+mình)?\s*(?:là|:)\s*([^.;!?]+)",
        r"(?:dài\s+hạn\s*:\s*)?(?:mình|tôi)\s+(?:vẫn\s+)?thích\s+([^.;!?]+)",
    )
    for pat in patterns:
        m = re.search(pat, clause, flags=re.IGNORECASE)
        if not m:
            continue
        raw = m.group(1)
        # Filter out non-interest items like drinks or response style phrases from a mixed list.
        parts = re.split(r"\s*,\s*|\s+và\s+", raw)
        kept: list[str] = []
        for part in parts:
            item = _clean_captured_phrase(part, ("nhé", "nha", "ạ", "hơn"))
            item_cf = item.casefold()
            if not item or len(item.split()) > 5:
                continue
            if any(
                non_interest in item_cf
                for non_interest in (
                    "cà phê", "trà", "cách giải thích", "cách trình bày", "câu trả lời",
                    "trả lời", "tin này", "kiểu", "so sánh", "chạy bộ", "lo-fi", "markdown",
                )
            ):
                continue
            kept.append(item)
        if kept:
            return _merge_unique_items("", ", ".join(kept))
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts with confidence scores in [0.0, 1.0].

    Supports Bonus B1 (confidence threshold) while cleanly handling corrections,
    questions, and noise.
    """

    results: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        sentence_conf = _clause_confidence(sentence)

        # Sentence-level extraction preserves comma-separated lists for style and interests.
        style = _extract_response_style(sentence)
        if style:
            prev = results.get("response_style")
            if prev:
                results["response_style"] = (_merge_unique_items(prev[0], style), max(prev[1], sentence_conf))
            else:
                results["response_style"] = (style, sentence_conf)

        interests = _extract_interests(sentence)
        if interests:
            prev = results.get("interests")
            if prev:
                results["interests"] = (_merge_unique_items(prev[0], interests), max(prev[1], sentence_conf))
            else:
                results["interests"] = (interests, sentence_conf)

        for clause in _split_clauses(sentence):
            conf = min(sentence_conf, _clause_confidence(clause))

            name = _extract_name(clause)
            if name:
                results["name"] = (name, conf)

            location = _extract_location(clause)
            if location:
                results["location"] = (location, conf)

            profession = _extract_profession(clause)
            if profession:
                results["profession"] = (profession, conf)

            drink = _extract_favorite_drink(clause)
            if drink:
                results["favorite_drink"] = (drink, conf)

            food = _extract_favorite_food(clause)
            if food:
                results["favorite_food"] = (food, conf)

            pet = _extract_pet(clause)
            if pet:
                results["pet"] = (pet, conf)

    return results


def extract_profile_updates(
    message: str,
    confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Convert raw user text into stable profile facts passing `confidence_threshold`."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, confidence) in scored.items()
        if confidence >= confidence_threshold
    }


def _short_snippet(text: str, max_chars: int = 96) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, prioritizing stable facts over filler."""

    if not messages or max_items <= 0:
        return ""

    pinned_facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for raw_line in content.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("- [Fact] ") and ":" in line:
                    body = line[len("- [Fact] ") :]
                    label, val = body.split(":", 1)
                    pinned_facts[label.strip()] = val.strip()
                else:
                    body = line.lstrip("- ").strip()
                    key_cf = body.casefold()
                    if body and key_cf not in seen_snippets:
                        seen_snippets.add(key_cf)
                        snippets.append(_short_snippet(body))
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for field_key, field_val in extracted.items():
                label = PROFILE_FIELDS.get(field_key, field_key)
                if field_key in _ADDITIVE_FIELDS and label in pinned_facts:
                    pinned_facts[label] = _merge_unique_items(pinned_facts[label], field_val)
                else:
                    pinned_facts[label] = field_val

        snippet = f"{role}: {_short_snippet(content)}"
        snippet_cf = snippet.casefold()
        if snippet_cf not in seen_snippets:
            seen_snippets.add(snippet_cf)
            snippets.append(snippet)

    lines: list[str] = []
    for label, val in pinned_facts.items():
        lines.append(f"- [Fact] {label}: {val}")

    remaining_slots = max(1, max_items - len(lines)) if len(lines) < max_items else 0
    if remaining_slots > 0 and snippets:
        for snippet in snippets[-remaining_slots:]:
            lines.append(f"- {snippet}")

    if not lines and snippets:
        lines = [f"- {s}" for s in snippets[-max_items:]]

    return "\n".join(lines[: max(max_items, len(pinned_facts))])


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages intact while summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages = entry["messages"]
        assert isinstance(messages, list)
        return estimate_tokens(summary) + sum(estimate_tokens(str(m.get("content", ""))) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages = entry["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if self._thread_tokens(entry) > self.threshold_tokens and len(messages) > keep:
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                to_summarize: list[dict[str, str]] = []
                prev_summary = str(entry["summary"]).strip()
                if prev_summary:
                    to_summarize.append({"role": "summary", "content": prev_summary})
                to_summarize.extend(older)
                entry["summary"] = summarize_messages(to_summarize)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        messages = entry["messages"]
        assert isinstance(messages, list)
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if entry is None:
            return 0
        return int(entry["compactions"])
