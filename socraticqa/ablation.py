"""Ablasyon / karşılaştırma deneyi (PRD §5.3): standart LLM tek başına vs. SocraticQA hattı.

python -m socraticqa.ablation [--n 100] [--mock]

Yöntem (AmbigQA test bölümü, simüle kullanıcı):
  * Muğlak sorularda "kullanıcının niyeti" = bir yorumun (qaPair) açık sorusu.
  * Baseline: yalnızca muğlak soruyu LLM'e verir.
  * SocraticQA: hat netleştirme sorar; simüle kullanıcı niyet sorusuyla cevap verir; hat nihai yanıtı üretir.
  * Doğruluk ölçütü: yanıt metni, niyet edilen yorumun altın cevaplarından birini içeriyor mu (normalize edilmiş eşleşme).
  * Net sorularda: gereksiz netleştirme oranı ve doğruluk.
Raporlanan "yanlış-ama-kendinden-emin yanıt oranı", halüsinasyonun kaba bir vekil ölçütüdür;
gerçek halüsinasyon oranı değildir ve %0 beklenmemelidir.
"""
from __future__ import annotations

import argparse
import json
import random

from .config import load_config, path_of
from .data_prep import read_jsonl
from .inference import load_backends
from .pipeline import Session, SocraticPipeline
from .text_utils import norm_answer

REFUSAL = "not sure"


def correct(answer: str, golds: list[str]) -> bool:
    a = norm_answer(answer)
    return any(norm_answer(g) and norm_answer(g) in a for g in golds)


def run_pipeline(pipe: SocraticPipeline, question: str, user_reply: str | None) -> dict:
    s = Session()
    r = pipe.step(s, question)
    asked = 0
    while r["action"] == "clarify":
        asked += 1
        r = pipe.step(s, user_reply or "I don't know")
    return {"answer": r["message"], "asked": asked, "cutoff": r.get("cutoff", False)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rng = random.Random(cfg["seed"])
    path = path_of(cfg, "data_processed") / "ablation_test.jsonl"
    items = read_jsonl(path) if path.exists() else []
    if not items:
        raise SystemExit("ablation_test.jsonl boş: AmbigQA olmadan ablasyon yapılamaz (README 'Veri').")
    amb = [x for x in items if x["ambiguous"]]
    clr = [x for x in items if not x["ambiguous"]]
    rng.shuffle(amb); rng.shuffle(clr)
    amb, clr = amb[: a.n], clr[: a.n]

    b = load_backends(cfg, "mock" if a.mock else "auto")
    pipe = SocraticPipeline(b, max_rounds=cfg["dialog"]["max_clarify_rounds"])

    stats = {"ambiguous": {"n": len(amb), "base_correct": 0, "base_refused": 0, "soc_correct": 0, "soc_refused": 0,
                           "soc_asked": 0, "soc_cutoff": 0},
             "clear": {"n": len(clr), "base_correct": 0, "soc_correct": 0, "soc_asked": 0}}
    rows = []
    for x in amb:
        intent = rng.choice(x["pairs"])
        base = b.synth.baseline_answer(x["question"])
        soc = run_pipeline(pipe, x["question"], intent["question"])
        st = stats["ambiguous"]
        st["base_correct"] += correct(base, intent["answers"])
        st["base_refused"] += REFUSAL in base.lower()
        st["soc_correct"] += correct(soc["answer"], intent["answers"])
        st["soc_refused"] += REFUSAL in soc["answer"].lower()
        st["soc_asked"] += soc["asked"] > 0
        st["soc_cutoff"] += soc["cutoff"]
        rows.append({"q": x["question"], "intent": intent["question"], "gold": intent["answers"][:3],
                     "baseline": base, "socratic": soc})
    for x in clr:
        base = b.synth.baseline_answer(x["question"])
        soc = run_pipeline(pipe, x["question"], None)
        stats["clear"]["base_correct"] += correct(base, x["answers"])
        stats["clear"]["soc_correct"] += correct(soc["answer"], x["answers"])
        stats["clear"]["soc_asked"] += soc["asked"] > 0

    def pct(v, n):
        return round(100 * v / n, 1) if n else None

    A, C = stats["ambiguous"], stats["clear"]
    summary = {
        "backends": b.info, "mock": b.is_mock,
        "ambiguous_questions": {
            "n": A["n"],
            "baseline_accuracy_%": pct(A["base_correct"], A["n"]),
            "socratic_accuracy_%": pct(A["soc_correct"], A["n"]),
            "baseline_wrong_confident_%": pct(A["n"] - A["base_correct"] - A["base_refused"], A["n"]),
            "socratic_wrong_confident_%": pct(A["n"] - A["soc_correct"] - A["soc_refused"], A["n"]),
            "socratic_clarification_rate_%": pct(A["soc_asked"], A["n"]),
            "socratic_hard_cutoff_%": pct(A["soc_cutoff"], A["n"]),
        },
        "clear_questions": {
            "n": C["n"],
            "baseline_accuracy_%": pct(C["base_correct"], C["n"]),
            "socratic_accuracy_%": pct(C["soc_correct"], C["n"]),
            "unnecessary_clarification_rate_%": pct(C["soc_asked"], C["n"]),
        },
    }
    out = path_of(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(out / "ablation_samples.jsonl", "w", encoding="utf-8") as f:
        for r in rows[:50]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    am, cl = summary["ambiguous_questions"], summary["clear_questions"]
    md = ["| Ölçüt | Standart LLM (tek başına) | SocraticQA hattı |", "|---|---|---|",
          f"| Muğlak sorularda doğruluk (n={am['n']}) | %{am['baseline_accuracy_%']} | %{am['socratic_accuracy_%']} |",
          f"| Muğlak: yanlış ama kendinden emin yanıt | %{am['baseline_wrong_confident_%']} | %{am['socratic_wrong_confident_%']} |",
          f"| Muğlak: netleştirme sorma oranı | %0 | %{am['socratic_clarification_rate_%']} |",
          f"| Net sorularda doğruluk (n={cl['n']}) | %{cl['baseline_accuracy_%']} | %{cl['socratic_accuracy_%']} |",
          f"| Net: gereksiz netleştirme oranı | %0 | %{cl['unnecessary_clarification_rate_%']} |"]
    (out / "ablation.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
