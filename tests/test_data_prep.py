import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from socraticqa.data_prep import (_normalize_hf, _normalize_official, assign_splits, build_ambig_question,
                                  load_clariq)
from socraticqa.metrics_utils import prf, tune_threshold
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def test_clariq_loads_and_labels():
    t = load_clariq(RAW, download=False)
    assert len(t) == 237
    assert sum(1 for x in t.values() if x["need"] == 1) == 29
    assert all(all(q for q, _ in x["qas"]) for x in t.values())


def test_ambigqa_official_and_hf_normalizers_agree():
    off = {"id": "1", "question": "Who played jaguar?", "annotations": [
        {"type": "multipleQAs", "qaPairs": [{"question": "Who played X in film A?", "answer": [["Bob"]]},
                                            {"question": "Who played X in film B?", "answer": [["Al"]]}]}]}
    hf = {"id": "1", "question": "Who played jaguar?", "annotations": {
        "type": ["multipleQAs"], "answer": [[]],
        "qaPairs": [{"question": ["Who played X in film A?", "Who played X in film B?"], "answer": [[["Bob"]], [["Al"]]]}]}}
    a, b = _normalize_official(off), _normalize_hf(hf)
    assert a["ambiguous"] and b["ambiguous"]
    assert [p["question"] for p in a["pairs"]] == [p["question"] for p in b["pairs"]]
    assert a["pairs"][0]["answers"] == ["Bob"] == b["pairs"][0]["answers"]
    single = _normalize_official({"id": "2", "question": "q", "annotations": [{"type": "singleAnswer", "answer": ["Paris"]}]})
    assert not single["ambiguous"] and single["answers"] == ["Paris"]


def test_clarifying_target_needs_two_distinct_options():
    assert build_ambig_question([{"question": "A?"}, {"question": "a?"}]) is None
    q = build_ambig_question([{"question": "A one?"}, {"question": "B two?"}])
    assert q == 'Do you mean "A one" or "B two"?'


def test_split_is_grouped_stratified_and_deterministic():
    labels = {f"g{i}": int(i % 3 == 0) for i in range(60)}
    s1, s2 = assign_splits(labels, [0.8, 0.1, 0.1], 7), assign_splits(labels, [0.8, 0.1, 0.1], 7)
    assert s1 == s2
    for lab in (0, 1):
        assert {s1[g] for g, l in labels.items() if l == lab} == {"train", "val", "test"}


def test_threshold_tuning_respects_min_recall():
    y = [1] * 10 + [0] * 10
    p = [0.9, 0.8, 0.75, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.3] + [0.5, 0.4, 0.35, 0.3, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05]
    t = tune_threshold(y, p, 0.85)
    assert t["met_min_recall"] and t["val_metrics"]["recall"] >= 0.85
    assert prf([1, 0], [1, 1])["false_positive_rate"] == 1.0
