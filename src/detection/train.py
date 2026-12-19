import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device} aktif.")

# Apple MPS için kararlı, hafif ve güçlü sınıflandırıcı
MODEL_NAME = "distilroberta-base"
OUTPUT_DIR = "models/deberta-detector"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Veri Yükleme
train_df = pd.read_parquet("data/processed/train.parquet")
val_df = pd.read_parquet("data/processed/val.parquet")

train_dataset = Dataset.from_pandas(train_df[["text", "label"]])
val_dataset = Dataset.from_pandas(val_df[["text", "label"]])

# 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

print("Veriler tokenize ediliyor...")
train_tokenized = train_dataset.map(tokenize_function, batched=True)
val_tokenized = val_dataset.map(tokenize_function, batched=True)

# 3. Metrikler
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="binary", zero_division=0)
    precision = precision_score(labels, predictions, average="binary", zero_division=0)
    recall = recall_score(labels, predictions, average="binary", zero_division=0)
    
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

# 4. Model Yapılandırması
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "CLEAR", 1: "AMBIGUOUS"},
    label2id={"CLEAR": 0, "AMBIGUOUS": 1}
)

# 5. Eğitim Parametreleri
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=32,       # DistilRoBERTa daha hafif olduğu için batch 32 yaptık
    per_device_eval_batch_size=64,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=50,
    save_total_limit=1,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

print(f"\n--- {MODEL_NAME} Eğitimi Başlıyor ---")
trainer.train()

# 6. Modeli Kaydetme
final_model_dir = os.path.join(OUTPUT_DIR, "best_model")
trainer.save_model(final_model_dir)
tokenizer.save_pretrained(final_model_dir)
print(f"\nModel başarıyla kaydedildi: {final_model_dir}")
