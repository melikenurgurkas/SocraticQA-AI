import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
import evaluate
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device} aktif.")

MODEL_NAME = "google/flan-t5-base"
OUTPUT_DIR = "models/flan-t5-clarifier"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Veri Yükleme
train_df = pd.read_parquet("data/processed/clarify_train.parquet")
val_df = pd.read_parquet("data/processed/clarify_val.parquet")

train_dataset = Dataset.from_pandas(train_df[["input_text", "target_text"]])
val_dataset = Dataset.from_pandas(val_df[["input_text", "target_text"]])

# 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=128,
        truncation=True,
        padding=False
    )
    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=64,
        truncation=True,
        padding=False
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Veriler tokenize ediliyor...")
train_tokenized = train_dataset.map(preprocess_function, batched=True, remove_columns=["input_text", "target_text"])
val_tokenized = val_dataset.map(preprocess_function, batched=True, remove_columns=["input_text", "target_text"])

# 3. Model ve LoRA / PEFT Yapılandırması
print("FLAN-T5-base modeli yükleniyor...")
base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q", "v"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# 4. Değerlendirme Metrikleri (ROUGE)
rouge_metric = evaluate.load("rouge")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]

    result = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    return {
        "rouge1": round(result["rouge1"], 4),
        "rouge2": round(result["rouge2"], 4),
        "rougeL": round(result["rougeL"], 4)
    }

# 5. Seq2Seq Eğitim Parametreleri
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    num_train_epochs=4,
    weight_decay=0.01,
    logging_steps=30,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    compute_metrics=compute_metrics
)

print("\n--- FLAN-T5 LoRA Sokratik Soru Üretici Eğitimi Başlıyor ---")
trainer.train()

# 6. Adaptör Ağırlıklarını Kaydetme
final_adapter_dir = os.path.join(OUTPUT_DIR, "best_lora_adapter")
model.save_pretrained(final_adapter_dir)
tokenizer.save_pretrained(final_adapter_dir)
print(f"\nLoRA adaptörü başarıyla kaydedildi: {final_adapter_dir}")
