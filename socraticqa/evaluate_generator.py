"""Soru üretici değerlendirmesi: BLEU-4, ROUGE-L, BERTScore (çoklu referans).

python -m socraticqa.evaluate_generator [--backend torch|onnx] [--limit 300] [--no-bertscore]
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

from .config import load_config, path_of
from .data_prep import read_jsonl
from .inference import HFGenerator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="değerlendirilecek en fazla bağlam sayısı (0=hepsi)")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--bert-model", default="distilbert-base-uncased")
    a = ap.parse_args()

    cfg = load_config(a.config)
    models, res = path_of(cfg, "models"), path_of(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    mdir = Path(a.model_dir) if a.model_dir else models / "generator" / ("hf" if a.backend == "torch" else "onnx_int8")
    gen = HFGenerator(mdir, onnx=a.backend == "onnx", max_target_length=cfg["generator"]["max_target_length"],
                      max_source_length=cfg["generator"]["max_source_length"])

    # Aynı bağlama ait tüm sorular birlikte referans olur
    groups: "OrderedDict[str, list[str]]" = OrderedDict()
    for r in read_jsonl(path_of(cfg, "data_processed") / "generator_test.jsonl"):
        groups.setdefault(r["text"], []).append(r["tgt"])
    items = list(groups.items())
    if a.limit:
        items = items[: a.limit]
    ctx = [k for k, _ in items]
    refs = [v for _, v in items]
    hyps = gen.generate_batch(ctx, num_beams=4)

    import sacrebleu
    from rouge_score import rouge_scorer

    k = max(len(r) for r in refs)
    padded = [[r[i % len(r)] for r in refs] for i in range(k)]   # sacrebleu: referans-akışı biçimi
    bleu = sacrebleu.corpus_bleu(hyps, padded)           # varsayılan: 4-gram (BLEU-4)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rl = sum(max(sc.score(r, h)["rougeL"].fmeasure for r in rs) for h, rs in zip(hyps, refs)) / len(hyps)

    out = {"backend": gen.kind, "n_contexts": len(hyps), "bleu4": bleu.score, "rougeL": rl * 100}
    if not a.no_bertscore:
        try:
            from bert_score import score as bscore

            _, _, f = bscore(hyps, refs, model_type=a.bert_model, lang="en", verbose=False)
            out["bertscore_f1"] = float(f.mean()) * 100
            out["bertscore_model"] = a.bert_model
        except Exception as e:  # noqa: BLE001
            out["bertscore_error"] = str(e)

    (res / f"generator_metrics_{gen.kind}.json").write_text(json.dumps(out, indent=2))
    with open(res / f"generator_samples_{gen.kind}.jsonl", "w", encoding="utf-8") as f:
        for c, h, r in list(zip(ctx, hyps, refs))[:100]:
            f.write(json.dumps({"context": c, "generated": h, "references": r[:3]}, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
