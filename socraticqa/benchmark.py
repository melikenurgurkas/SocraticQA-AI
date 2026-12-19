"""CPU gecikme ölçümü: PRD'deki 'toplam yanıt süresi < 1 sn (netleştirme turu)' hedefini kontrol eder.

python -m socraticqa.benchmark [--runs 20]
Ölçülen: dedektör + soru üretici (LLM sentezi hariç; LLM süresi ayrıca raporlanır).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from .config import load_config, path_of
from .inference import load_backends
from .pipeline import SocraticPipeline

QUERIES = ["How fast is a jaguar?", "Tell me about mercury", "Who won the cup?", "What is the capital of France?",
           "When was it released?"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--with-llm", action="store_true", help="LLM sentez süresini de ölç")
    a = ap.parse_args()
    cfg = load_config(a.config)
    b = load_backends(cfg)
    pipe = SocraticPipeline(b)
    pipe.detect(QUERIES[0]); pipe.clarify(QUERIES[0])  # ısınma
    det, clar, llm = [], [], []
    for i in range(a.runs):
        q = QUERIES[i % len(QUERIES)]
        t = time.perf_counter(); pipe.detect(q); det.append(time.perf_counter() - t)
        t = time.perf_counter(); pipe.clarify(q); clar.append(time.perf_counter() - t)
        if a.with_llm and i < 3:
            t = time.perf_counter(); b.synth.answer(q); llm.append(time.perf_counter() - t)
    r = {"backends": b.info,
         "detector_ms_median": statistics.median(det) * 1000,
         "generator_ms_median": statistics.median(clar) * 1000,
         "clarify_round_ms_median": (statistics.median(det) + statistics.median(clar)) * 1000}
    r["target_under_1s_met"] = r["clarify_round_ms_median"] < 1000
    if llm:
        r["llm_answer_s_median"] = statistics.median(llm)
    out = path_of(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
