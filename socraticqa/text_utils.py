from __future__ import annotations

import re

GEN_PREFIX = "clarify: context: "


def history_to_text(history: list[tuple[str, str]] | list[list[str]]) -> str:
    """Netleştirme geçmişini dedektörün ikinci cümlesi olarak biçimlendirir."""
    return " ".join(f"Q: {q.strip()} A: {a.strip()}" for q, a in history)


def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", q).strip()
    if not q:
        return q
    q = q[0].upper() + q[1:]
    if not q.endswith("?"):
        q = q.rstrip(".!") + "?"
    return q


def generator_source(query: str) -> str:
    return f"{GEN_PREFIX}{query.strip()}"


def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def norm_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
