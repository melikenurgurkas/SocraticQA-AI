import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = "data/raw/data"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

def build_clarification_dataset():
    train_path = os.path.join(RAW_DIR, "train.tsv")
    dev_path = os.path.join(RAW_DIR, "dev.tsv")

    dfs = []
    for path in [train_path, dev_path]:
        if os.path.exists(path):
            print(f"Yükleniyor: {path}")
            df = pd.read_csv(path, sep="\t")
            dfs.append(df)

    if not dfs:
        print("Hata: Veri dosyaları bulunamadı!")
        return

    full_df = pd.concat(dfs, ignore_index=True)

    # 1. Filtreleme: clarification_need > 1 (netleştirme gerektirenler)
    filtered = full_df[full_df["clarification_need"] > 1].copy()

    records = []
    for _, row in filtered.iterrows():
        user_query = str(row.get("initial_request", "")).strip()
        clarifying_q = str(row.get("question", "")).strip()

        # Boş olmayan ve geçerli çiftleri al
        if user_query and clarifying_q and clarifying_q.lower() != "nan":
            records.append({
                "input_text": f"clarify: {user_query}",
                "target_text": clarifying_q
            })

    df = pd.DataFrame(records).drop_duplicates()
    print(f"\nToplam eşleşen Soru-Netleştirme çifti: {len(df)}")

    # PRD standardı: %80 Train, %10 Val, %10 Test
    train_data, temp_data = train_test_split(df, test_size=0.20, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=0.50, random_state=42)

    train_data.to_parquet(os.path.join(PROCESSED_DIR, "clarify_train.parquet"), index=False)
    val_data.to_parquet(os.path.join(PROCESSED_DIR, "clarify_val.parquet"), index=False)
    test_data.to_parquet(os.path.join(PROCESSED_DIR, "clarify_test.parquet"), index=False)

    print("\nSeq2Seq veri setleri başarıyla kaydedildi:")
    print(f"- Train: {len(train_data)} adet -> {PROCESSED_DIR}/clarify_train.parquet")
    print(f"- Val  : {len(val_data)} adet -> {PROCESSED_DIR}/clarify_val.parquet")
    print(f"- Test : {len(test_data)} adet -> {PROCESSED_DIR}/clarify_test.parquet")

if __name__ == "__main__":
    build_clarification_dataset()
