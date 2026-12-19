"""Aşama 1: DeBERTa-v3-small ile belirsizlik tespiti (ikili sınıflandırma) fine-tune.

python -m socraticqa.train_detector [--quick] [--ckpt-dir /content/drive/MyDrive/socratic/detector_ckpt]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from .config import load_config, path_of
from .data_prep import read_jsonl
from .metrics_utils import prf, tune_threshold


def encode(tok, rows: list[dict], max_len: int) -> Dataset:
    feats = []
    for r in rows:
        e = tok(r["text"], r["history"] or None, truncation=True, max_length=max_len)
        e["labels"] = int(r["label"])
        feats.append({k: e[k] for k in e.keys() if k in ("input_ids", "attention_mask", "token_type_ids")} | {"labels": e["labels"]})
    return Dataset.from_list(feats)


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = self.class_weights.to(out.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss


def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    m = prf(p.label_ids, preds)
    return {k: m[k] for k in ("accuracy", "precision", "recall", "f1")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt-dir", default=None, help="Checkpoint klasörü (Colab'da Google Drive yolu verin)")
    ap.add_argument("--quick", action="store_true", help="Hızlı duman testi: 1 epoch, az örnek")
    a = ap.parse_args()

    cfg = load_config(a.config)
    c = cfg["detector"]
    set_seed(cfg["seed"])
    data = path_of(cfg, "data_processed")
    out_root = path_of(cfg, "models") / "detector"
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_root / "checkpoints"
    final_dir = out_root / "hf"

    train, val = read_jsonl(data / "detector_train.jsonl"), read_jsonl(data / "detector_val.jsonl")
    if a.quick:
        train, val = train[:200], val[:60]
    tok = AutoTokenizer.from_pretrained(c["base_model"])
    ds_tr, ds_va = encode(tok, train, c["max_length"]), encode(tok, val, c["max_length"])

    labels = np.array([r["label"] for r in train])
    counts = np.bincount(labels, minlength=2).astype(float)
    weights = torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float)
    print(f"sınıf sayıları={counts.tolist()}  sınıf ağırlıkları={weights.tolist()}")

    model = AutoModelForSequenceClassification.from_pretrained(
        c["base_model"], num_labels=2, id2label={0: "clear", 1: "ambiguous"}, label2id={"clear": 0, "ambiguous": 1}).float()  # transformers 5: ağırlıklar fp16 gelebilir

    bs = c["batch_size"]
    steps_per_epoch = max(1, len(ds_tr) // bs)
    every = max(1, min(c["save_steps"], steps_per_epoch))
    n_epochs = 1 if a.quick else c["epochs"]
    warmup = max(1, int(0.1 * steps_per_epoch * n_epochs))
    args = TrainingArguments(
        output_dir=str(ckpt_dir), per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2,
        learning_rate=c["lr"], num_train_epochs=n_epochs, weight_decay=0.01, warmup_steps=warmup,
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        logging_steps=max(1, min(25, every)), report_to="none", fp16=torch.cuda.is_available(), seed=cfg["seed"])

    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va, processing_class=tok,
                              data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                              class_weights=weights)
    last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    if last:
        print(f"Checkpoint'ten devam ediliyor: {last}")
    trainer.train(resume_from_checkpoint=last)

    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))

    # Eşik ayarı: recall >= min_recall koşuluyla precision'ı en yükseğe çıkar
    pred = trainer.predict(ds_va)
    p1 = torch.softmax(torch.tensor(pred.predictions), -1)[:, 1].numpy()
    tuned = tune_threshold([r["label"] for r in val], p1, c["min_recall"])
    (final_dir / "threshold.json").write_text(json.dumps(tuned, indent=2))
    print("Eşik:", json.dumps(tuned, indent=2))

    res = path_of(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    (res / "detector_train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    (res / "detector_threshold.json").write_text(json.dumps(tuned, indent=2))
    print(f"Model kaydedildi -> {final_dir}")


if __name__ == "__main__":
    main()
