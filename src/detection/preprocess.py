import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_ambigqa(file_path):
    print(f"Loading AmbigQA from {file_path}...")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    rows = []
    for item in data:
        q = item.get("question", "").strip()
        annotations = item.get("annotations", [])
        if not q or not annotations:
            continue
        
        # Eğer annotations içinde en az bir 'multipleQAs' varsa muğlak (1), hepsi singleAnswer ise net (0)
        types = [ann.get("type") for ann in annotations if "type" in ann]
        if "multipleQAs" in types:
            label = 1
        elif "singleAnswer" in types:
            label = 0
        else:
            continue
            
        rows.append({"text": q, "label": label, "source": "ambigqa"})
        
    df = pd.DataFrame(rows)
    print(f"AmbigQA loaded: {len(df)} samples.")
    return df

def load_clariq(file_path):
    print(f"Loading ClariQ from {file_path}...")
    df_raw = pd.read_csv(file_path, sep="\t")
    
    # ClariQ sütun isimlerini normalize edelim
    # query / topic ve clarification_need sütunlarını arıyoruz
    text_col = None
    for col in ["query", "topic", "question", "initial_request"]:
        if col in df_raw.columns:
            text_col = col
            break
            
    label_col = "clarification_need" if "clarification_need" in df_raw.columns else None
    
    if text_col is None or label_col is None:
        print(f"Uyarı: ClariQ sütunları eşleşmedi. Mevcut sütunlar: {df_raw.columns.tolist()}")
        return pd.DataFrame(columns=["text", "label", "source"])
        
    rows = []
    for _, row in df_raw.iterrows():
        text = str(row[text_col]).strip()
        try:
            score = float(row[label_col])
        except (ValueError, TypeError):
            continue
            
        if not text or pd.isna(score):
            continue
            
        # Skor 1 ise Net (0), 2 veya daha büyükse Muğlak / Clarification Needed (1)
        label = 0 if score <= 1.5 else 1
        rows.append({"text": text, "label": label, "source": "clariq"})
        
    df = pd.DataFrame(rows).drop_duplicates(subset=["text"])
    print(f"ClariQ loaded: {len(df)} samples.")
    return df

def main():
    # 1. AmbigQA yükle
    ambig_train_path = "data/raw/train_light.json"
    ambig_dev_path = "data/raw/dev_light.json"
    
    dfs = []
    if os.path.exists(ambig_train_path):
        dfs.append(load_ambigqa(ambig_train_path))
    if os.path.exists(ambig_dev_path):
        dfs.append(load_ambigqa(ambig_dev_path))
        
    # 2. ClariQ yükle
    clariq_train_path = "data/raw/data/train.tsv"
    clariq_dev_path = "data/raw/data/dev.tsv"
    
    if os.path.exists(clariq_train_path):
        dfs.append(load_clariq(clariq_train_path))
    if os.path.exists(clariq_dev_path):
        dfs.append(load_clariq(clariq_dev_path))
        
    if not dfs:
        print("Hata: Hiçbir veri seti yüklenemedi!")
        return

    full_df = pd.concat(dfs, ignore_index=True)
    # Metin bazında tekrarları kaldır
    full_df = full_df.drop_duplicates(subset=["text"]).dropna()
    
    print("\n--- Toplam Veri Dağılımı ---")
    print(f"Toplam Örnek: {len(full_df)}")
    print(full_df["label"].value_counts(normalize=False))
    print(full_df["label"].value_counts(normalize=True).round(3))
    
    # %80 Train, %10 Val, %10 Test (PRD Bölüm 4.2 standardı)
    train_df, temp_df = train_test_split(
        full_df, test_size=0.20, random_state=42, stratify=full_df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
    )
    
    # Kaydet
    train_df.to_parquet(os.path.join(PROCESSED_DIR, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(PROCESSED_DIR, "val.parquet"), index=False)
    test_df.to_parquet(os.path.join(PROCESSED_DIR, "test.parquet"), index=False)
    
    print("\nVeri setleri başarıyla kaydedildi:")
    print(f"- Train: {len(train_df)} adet -> {PROCESSED_DIR}/train.parquet")
    print(f"- Val  : {len(val_df)} adet -> {PROCESSED_DIR}/val.parquet")
    print(f"- Test : {len(test_df)} adet -> {PROCESSED_DIR}/test.parquet")

if __name__ == "__main__":
    main()
