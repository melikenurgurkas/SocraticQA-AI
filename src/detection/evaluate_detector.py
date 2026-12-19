import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "models/deberta-detector/best_model"
TEST_DATA_PATH = "data/processed/test.parquet"
OUTPUT_DIR = "models/deberta-detector"

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Hata: Model ağırlıkları henüz kaydedilmemiş ({MODEL_PATH}). Eğitimin bitmesini bekleyin.")
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Test cihazı: {device}")

    # 1. Modeli ve Tokenizer'ı Yükle
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    # 2. Test Verisini Yükle
    test_df = pd.read_parquet(TEST_DATA_PATH)
    print(f"Test verisi: {len(test_df)} adet örnek yüklendi.")

    texts = test_df["text"].tolist()
    true_labels = test_df["label"].tolist()

    # 3. Çıkarım (Batch Inference)
    batch_size = 32
    preds = []
    
    print("Test kümesi üzerinde tahminler alınıyor...")
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            preds.extend(predictions)

    # 4. Sayısal Metrikler (PRD Bölüm 5)
    target_names = ["CLEAR (0)", "AMBIGUOUS (1)"]
    print("\n--- Sınıflandırma Raporu ---")
    report = classification_report(true_labels, preds, target_names=target_names, digits=4)
    print(report)

    # Raporu metin olarak kaydet
    with open(os.path.join(OUTPUT_DIR, "test_metrics.txt"), "w") as f:
        f.write(report)

    # 5. Confusion Matrix Görseli (Rapor / Jüri için)
    cm = confusion_matrix(true_labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.title("DeBERTa-v3-small Belirsizlik Tespiti - Hata Matrisi")
    plt.xlabel("Tahmin Edilen (Predicted)")
    plt.ylabel("Gerçek (Actual)")
    plt.tight_layout()

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    print(f"\nHata matrisi kaydedildi: {cm_path}")
    print(f"Metrik raporu kaydedildi: {OUTPUT_DIR}/test_metrics.txt")

if __name__ == "__main__":
    main()
