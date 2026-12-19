"""Dedektör değerlendirmesi: Confusion Matrix, Precision/Recall/F1, kayıp grafiği.

python -m socraticqa.evaluate_detector [--backend torch|onnx] [--model-dir models/detector/hf]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, path_of
from .data_prep import read_jsonl
from .inference import HFDetector
from .metrics_utils import prf


def plot_confusion(m: dict, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Net", "Muğlak"])
    ax.set_yticks([0, 1], ["Net", "Muğlak"])
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_loss(log_path: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = json.loads(log_path.read_text())
    tr = [(x["step"], x["loss"]) for x in log if "loss" in x]
    ev = [(x["step"], x["eval_loss"]) for x in log if "eval_loss" in x]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if tr:
        ax.plot(*zip(*tr), label="train loss")
    if ev:
        ax.plot(*zip(*ev), label="val loss", marker="o")
    ax.set_xlabel("adım")
    ax.set_ylabel("kayıp")
    ax.legend()
    ax.set_title("Dedektör eğitim kaybı")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--tag", default=None, help="Çıktı dosyası eki (ör. int8)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    models, res = path_of(cfg, "models"), path_of(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    mdir = Path(a.model_dir) if a.model_dir else models / "detector" / ("hf" if a.backend == "torch" else "onnx_int8")
    det = HFDetector(mdir, onnx=a.backend == "onnx", max_length=cfg["detector"]["max_length"])
    tag = a.tag or det.kind

    rows = read_jsonl(path_of(cfg, "data_processed") / "detector_test.jsonl")
    probs = det.predict_batch([r["text"] for r in rows], [r["history"] for r in rows])
    y = [r["label"] for r in rows]
    pred = [int(p >= det.threshold) for p in probs]

    out = {"model_dir": str(mdir), "backend": det.kind, "threshold": det.threshold, "overall": prf(y, pred)}
    for name, sel in (("initial_queries", lambda r: not r["aug"]), ("resolved_contexts", lambda r: r["aug"])):
        idx = [i for i, r in enumerate(rows) if sel(r)]
        if idx:
            out[name] = prf([y[i] for i in idx], [pred[i] for i in idx])
    for src in sorted({r["source"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["source"] == src]
        out[f"source_{src}"] = prf([y[i] for i in idx], [pred[i] for i in idx])
    out["recall_target_met"] = out["overall"]["recall"] >= cfg["detector"]["min_recall"]

    (res / f"detector_metrics_{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    plot_confusion(out["overall"], res / f"detector_confusion_{tag}.png", f"Dedektör ({tag}) test")
    log = res / "detector_train_log.json"
    if log.exists():
        plot_loss(log, res / "detector_loss.png")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
