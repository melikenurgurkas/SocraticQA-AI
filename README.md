# SocraticQA-AI

Belirsizlik duyarlı, halüsinasyon önleyici **Sokratik diyalog ajanı** (Derin Öğrenme dersi projesi, PRD v2.0.0).

Soru muğlaksa cevap uydurmaz, önce netleştirme sorusu sorar; bağlam tamamlanınca yanıtlar.

```
kullanıcı sorusu ─► [1] DeBERTa-v3-small ─ net ──────────────────────────┐
                    belirsizlik dedektörü                                 ▼
                         │ muğlak                              [3] SmolLM2-1.7B (GGUF, CPU)
                         ▼                                       nihai yanıt sentezi
                    [2] FLAN-T5-base + LoRA ─► netleştirme sorusu ─► kullanıcı yanıtı ─┐
                    (en fazla 2 tur; sonra en olası 2 senaryoyla yanıt)  ◄──────────────┘
```

## Durum: ne hazır, ne yapılması gerekiyor

| Parça | Durum |
|---|---|
| Veri hattı (ClariQ + AmbigQA, 80/10/10 grup bazlı bölme) | Hazır ve **gerçek AmbigQA ile çalıştırıldı**: 12.275 grup, dedektör eğitim kümesi 12.327 örnek (7.424 net / 4.903 muğlak), ablasyon test kümesi 1.201 soru |
| DeBERTa eğitimi, eşik ayarı (recall ≥ %85), Confusion Matrix / kayıp grafiği | Yazıldı; küçük sahte modelle uçtan uca çalıştırıldı |
| FLAN-T5 + LoRA eğitimi, BLEU-4 / ROUGE-L / BERTScore | Yazıldı; küçük sahte modelle uçtan uca çalıştırıldı |
| ONNX + INT8 dönüşümü, gecikme ölçümü | Yazıldı; küçük sahte modelle çalıştırıldı (yalnızca transformers 4.x) |
| FastAPI (`/detect` `/clarify` `/generate` + `/chat`), Streamlit arayüzü, Docker | Yazıldı; mock modda test edildi (11 test geçiyor) |
| Ablasyon deneyi, rapor şablonu | Yazıldı; mock bileşenlerle denendi |
| **Yeni DeBERTa dedektörü ve yeni FLAN-T5 modeli (gerçek metrikler)** | **Henüz eğitilmedi.** Aşağıdaki Colab adımını çalıştırmanız gerekir |

Kod, sahte (rastgele ağırlıklı, küçük) modellerle hem transformers 4.57 hem 5.20.2 altında denendi; gerçek DeBERTa/FLAN-T5 ağırlıkları Hugging Face'e erişim olmadığı için burada indirilemedi ve eğitilemedi.
`results/` boş geldi, rapordaki hiçbir sayı uydurulmadı. Sayılar eğitim bitince `make_report` ile gerçek ölçümlerden dolar.

## Mevcut çalışmanla ilişkisi

Bu klasörde zaten vardı ve **hiçbirine dokunulmadı**: `src/` (v1: `detection/`, `clarification/`, `api/`, `pipeline.py`), `models/deberta-detector`, `models/flan-t5-clarifier`, `data/processed/*.parquet`, `data/raw/` (AmbigQA + ClariQ deposu), `venv/`, `.git`. Yeni kod ayrı pakette (`socraticqa/`) durur.

| Konu | Önceki çalışma (v1, `src/`) | Bu sürüm (`socraticqa/`) |
|---|---|---|
| Dedektör taban modeli | `distilroberta-base` (klasör adı `deberta-detector` yanıltıcı) | PRD'deki `microsoft/deberta-v3-small` |
| Dedektör sonucu | Test doğruluğu 0.697; muğlak sınıf P 0.715 / **R 0.782** (PRD hedefi ≥ 0.85'in altında) | Sınıf ağırlıklı kayıp + recall ≥ %85 için eşik ayarı |
| Dedektör ağırlıkları | `best_model/` içinde `model.safetensors` **yok** (yalnızca config/tokenizer), yüklenemez | Yeniden eğitilecek |
| Soru üretici | FLAN-T5 + LoRA (yalnızca ClariQ, q/v), ROUGE-L 0.363 | AmbigQA + ClariQ, q/k/v/o, BLEU/ROUGE/BERTScore |
| Veri bölme | Metin bazlı rastgele bölme | Soru/konu grubu bazlı, sınıf dengeli (sızıntı yok) |
| AmbigQA | `data/raw/train_light.json`, `dev_light.json` | Aynı dosyalar `data/raw/ambigqa/` içine kopyalandı |

**Eski LoRA adaptörün yeni sistemde otomatik kullanılır:** `models/generator/hf` yoksa `models/flan-t5-clarifier/best_lora_adapter` yüklenir (taban `flan-t5-base` ilk kullanımda indirilir). Yani yeni eğitim bitmeden de gerçek bir soru üretici çalışır. Dedektör için kullanılabilir ağırlık olmadığından dedektör o zamana kadar sezgisel sahtedir (arayüzde uyarı çıkar).

## 1. Hızlı demo (eğitim gerektirmez)

```bash
cd ~/Desktop/SocraticQA-AI
bash scripts/setup_mac.sh          # mevcut venv'e eksik paketleri kurar, testleri çalıştırır
source venv/bin/activate
SOCRATIC_MODE=mock streamlit run app.py
```

Mock modda sezgisel sahte bileşenler kullanılır (arayüzde sarı uyarıyla belirtilir). Akışı ve arayüzü gösterir, gerçek model değildir.

## 2. Veri

- **ClariQ**: `data/raw/clariq/` içinde hazır (train/dev; önceki çalışmandaki `data/raw/data/` ile aynı dosyalar). 237 konu; yalnızca 29'u "net", tek başına dedektör için yetersiz.
- **AmbigQA (light)**: `data/raw/ambigqa/train_light.json` ve `dev_light.json` önceki çalışmandan kopyalandı (10.036 + 2.002 soru). Eksikse `data_prep` resmi zip'i, olmazsa Hugging Face `sewon/ambig_qa` kaynağını dener. Çıktıda `ambigqa_available: true` görmelisiniz.
- Etiketleme, bölme ve "netleşmiş bağlam artırımı" ayrıntıları `docs/RAPOR_TEMPLATE.md` §4'te.

## 3. Eğitim (önerilen yol: Google Colab T4)

1. `SocraticQA-AI.zip` dosyasını Google Drive `MyDrive/` içine yükleyin.
2. `notebooks/SocraticQA_Colab.ipynb` dosyasını Colab'da açın, T4 GPU seçin, hücreleri sırayla çalıştırın.
3. Checkpoint her 200 adımda Drive'a yazılır, kopma olursa aynı hücreyi tekrar çalıştırın, devam eder.
4. Bitince Drive'daki `socratic_out/models.zip` içindeki `detector/` ve `generator/` klasörlerini projedeki `models/` altına açın.

Aynı adımlar yerelde: `bash scripts/run_pipeline_all.sh` (GPU yoksa dedektör yavaş, T5 çok yavaş olur; hızlı deneme için `--quick`).

## 4. Çalıştırma

```bash
python -m socraticqa.fetch_models            # SmolLM2-1.7B Q4_K_M GGUF (~1.1 GB) bir kez indirilir
uvicorn socraticqa.api:app --port 8000       # API   (docs: http://localhost:8000/docs)
streamlit run app.py                         # Arayüz
SOCRATIC_API_URL=http://localhost:8000 streamlit run app.py   # arayüz API'ye bağlansın
docker compose up --build                    # API + arayüz (modeller ./models'ten bağlanır)
```

`models/` altında ne varsa o kullanılır (öncelik `onnx_int8` > `hf` > mock) ve eksikler arayüzde/`/health` çıktısında uyarı olarak görünür.
`llama-cpp-python` kurulamazsa `configs/default.yaml` içinde `synth.backend: transformers` yapın (daha yavaş, ~7 GB RAM).

API örneği:

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"How fast is a jaguar?"}'
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"the animal","session_id":"<önceki yanıttaki session_id>"}'
```

## 5. Deney çıktıları ve rapor

```bash
python -m socraticqa.evaluate_detector      # results/detector_metrics_*.json, confusion matrix, kayıp grafiği
python -m socraticqa.evaluate_generator     # BLEU-4, ROUGE-L, BERTScore
python -m socraticqa.benchmark              # CPU gecikmesi (< 1 sn hedefi)
python -m socraticqa.ablation --n 100       # standart LLM vs SocraticQA (AmbigQA gerekir)
python -m socraticqa.make_report            # docs/RAPOR.md (şablon + gerçek ölçümler)
```

Ablasyon "halüsinasyon %0" göstermez; ölçülen şey *yanlış ama kendinden emin yanıt oranı* ve doğruluktur. PRD'deki "%0'a yakın" iddiasını sonuçlar desteklemezse raporda dürüstçe yazın.

## 6. PRD'den sapmalar ve bilinen sınırlar

- Dedektör `[CLS] sorgu [SEP] netleştirme geçmişi [SEP]` biçiminde girdi alır; diyalog sonrası bağlamı görebilmesi için eğitime sentetik "netleşmiş bağlam" örnekleri eklenir. "Geçmiş var ⇒ net" kısayolunu öğrenme riski vardır.
- Soru üretici 2. turda ek eğitim görmemiştir; tekrarı önlemek için aday sorulardan öncekine benzemeyen seçilir.
- Dikkat haritası PyTorch dedektöründen alınır; ONNX modelinde dikkat çıkışı yoktur (yanında `models/detector/hf` varsa otomatik kullanılır).
- Modeller İngilizcedir (PRD'deki taban modeller). Arayüz Türkçe, girdiler İngilizce olmalı.
- ONNX/INT8 dışa aktarma `optimum-onnx` gerektirir ve bu paket şu an `transformers<4.58` ister; mevcut venv'indeki transformers 5.x ile **kurulmaz**. Bu adımı Colab'da (not defteri sürümü sabitler) ya da ayrı bir venv'de `requirements-onnx.txt` ile yapın. ONNX modelleri yoksa sistem PyTorch'a düşer. INT8 sonrası F1'i fp32 ile karşılaştırın (`evaluate_detector --backend onnx`).
- Gecikme ve kalite rakamları yalnızca gerçek modellerle ölçülünce geçerlidir.

## Dizin

```
configs/default.yaml     tüm hiperparametreler    socraticqa/   kaynak kodu
app.py                   Streamlit arayüzü         tests/        pytest (mock + veri)
data/raw/clariq/         hazır ClariQ              notebooks/    Colab not defteri
docs/RAPOR_TEMPLATE.md   akademik rapor şablonu    scripts/      kurulum + uçtan uca betik
```
