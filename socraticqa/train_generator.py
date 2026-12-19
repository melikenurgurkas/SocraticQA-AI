"""Aşama 2: FLAN-T5-base'i LoRA (PEFT) ile netleştirme sorusu üretimi için eğitir.

python -m socraticqa.train_generator [--quick] [--ckpt-dir /content/drive/MyDrive/socratic/gen_ckpt]
Çıktı: models/generator/lora (adaptör) ve models/generator/hf (adaptör birleştirilmiş tam model).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from .config import load_config, path_of
from .data_prep import read_jsonl


def encode(tok, rows, ms, mt) -> Dataset:
    enc = tok([r["src"] for r in rows], max_length=ms, truncation=True)
    lab = tok(text_target=[r["tgt"] for r in rows], max_length=mt, truncation=True)
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab["input_ids"]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    c = cfg["generator"]
    set_seed(cfg["seed"])
    data = path_of(cfg, "data_processed")
    out_root = path_of(cfg, "models") / "generator"
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else out_root / "checkpoints"

    train, val = read_jsonl(data / "generator_train.jsonl"), read_jsonl(data / "generator_val.jsonl")
    if a.quick:
        train, val = train[:160], val[:40]
    tok = AutoTokenizer.from_pretrained(c["base_model"])
    ds_tr = encode(tok, train, c["max_source_length"], c["max_target_length"])
    ds_va = encode(tok, val, c["max_source_length"], c["max_target_length"])

    model = AutoModelForSeq2SeqLM.from_pretrained(c["base_model"]).float()
    l = c["lora"]
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=l["r"], lora_alpha=l["alpha"],
                                             lora_dropout=l["dropout"], target_modules=l["target_modules"]))
    model.print_trainable_parameters()

    bs = c["batch_size"]
    steps_per_epoch = max(1, len(ds_tr) // bs)
    every = max(1, min(c["save_steps"], steps_per_epoch))
    n_epochs = 1 if a.quick else c["epochs"]
    warmup = max(1, int(0.05 * steps_per_epoch * n_epochs))
    args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt_dir), per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2,
        learning_rate=c["lr"], num_train_epochs=n_epochs, warmup_steps=warmup, weight_decay=0.01,
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=max(1, min(25, every)), report_to="none",
        fp16=False,  # FLAN-T5 fp16'da NaN üretebilir; T4'te fp32 + LoRA yeterince hızlı
        predict_with_generate=False, seed=cfg["seed"])

    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va, processing_class=tok,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100))
    last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    if last:
        print(f"Checkpoint'ten devam ediliyor: {last}")
    trainer.train(resume_from_checkpoint=last)

    (out_root / "lora").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_root / "lora"))
    merged = model.merge_and_unload()
    (out_root / "hf").mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_root / "hf"))
    tok.save_pretrained(str(out_root / "hf"))

    res = path_of(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    (res / "generator_train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"Birleştirilmiş model -> {out_root / 'hf'}")


if __name__ == "__main__":
    main()
