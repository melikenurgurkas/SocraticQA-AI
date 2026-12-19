# SocraticQA-AI: Belirsizlik Duyarlı ve Halüsinasyon Önleyici Sokratik Diyalog Ajanı

**Ders:** Derin Öğrenme — Bilgisayar Mühendisliği, Afyon Kocatepe Üniversitesi
**Sürüm:** 2.0.0 · **Öğrenci:** _(ad soyad, numara)_

> Bu rapor şablonudur. `{{...}}` alanları `python -m socraticqa.make_report` ile `results/` klasöründeki
> gerçek ölçümlerden doldurulur; "—" görünen yer henüz ölçülmemiş demektir. Yorum ve tartışma bölümlerini
> kendi sonuçlarınıza göre yeniden yazın.

## 1. Özet
Büyük dil modelleri eksik bağlamlı ya da çok anlamlı sorularda varsayımla yanıt üretip halüsinasyona kayabilir.
SocraticQA-AI, belirsizliği ayrı bir sınıflandırıcıyla (DeBERTa-v3-small) tespit eder, belirsizse FLAN-T5-base
(LoRA) ile netleştirme sorusu üretir ve yalnızca bağlam tamamlanınca küçük bir LLM (SmolLM2-1.7B, Q4_K_M GGUF)
ile nihai yanıtı sentezler. Karar ve üretim ayrıldığı için sistem şeffaftır ve CPU'da çalışır.

## 2. Problem ve Motivasyon
- **Erken çıkarsama:** "How fast is a jaguar?" gibi bir soruda hayvan mı otomobil mi kastedildiği sorulmadan yanıt üretilir.
- **Donanım bariyeri:** 7B+ modeller yerel/gömülü sistemlerde çalışmaz.
- **Kontrolsüz üretim:** Tek aşamalı modelde karar ve üretim iç içedir; hata nedeni izlenemez.

## 3. Sistem Mimarisi
| Aşama | Model | Görev | Çalışma ortamı |
|---|---|---|---|
| 1 | microsoft/deberta-v3-small (~44M) | Net/Muğlak ikili sınıflandırma | CPU, ONNX INT8 |
| 2 | google/flan-t5-base (~248M) + LoRA | Netleştirme sorusu üretimi | CPU, ONNX INT8 |
| 3 | SmolLM2-1.7B-Instruct Q4_K_M | Nihai yanıt sentezi | CPU, llama.cpp |

Oturum yöneticisi netleştirme geçmişini tutar. En fazla **2 tur** soru sorulur; sonra hâlâ muğlaksa model
en olası iki senaryoyu sıralayarak yanıtlar (sonsuz döngü önlemi).

## 4. Veri
Kaynaklar: AmbigQA (light) ve ClariQ. Gruplar (soru/konu) bazında, sınıf dengeli %80/%10/%10 bölme.
Toplam grup: {{stats.groups}} · AmbigQA kullanıldı mı: {{stats.ambigqa_available}}

| Bölüm | Dedektör örneği | Üretici örneği |
|---|---|---|
| Eğitim | {{stats.detector_train.n}} | {{stats.generator_train.n}} |
| Doğrulama | {{stats.detector_val.n}} | {{stats.generator_val.n}} |
| Test | {{stats.detector_test.n}} | {{stats.generator_test.n}} |

**Etiketleme.** ClariQ: `clarification_need=1` → net (0), 2–4 → muğlak (1). AmbigQA: en az bir anotatör
`multipleQAs` işaretlediyse muğlak, aksi halde net. **Netleşmiş bağlam artırımı:** muğlak örneklerin bir kısmı için
"soru + kullanıcı yanıtı" eklenmiş hâli net (0) etiketiyle eklenir; böylece dedektör diyalog sonrası bağlamı da görür.
Soru üretici hedefleri: ClariQ'daki insan yazımı netleştirme soruları; AmbigQA'da ayrıştırılmış soruların
`Do you mean "A" or "B"?` biçiminde birleştirilmesi.

## 5. Deneysel Kurulum
Eğitim: Google Colab T4. Dedektör: ağırlıklı çapraz entropi, AdamW, lr 3e-5, her 200 adımda checkpoint.
Üretici: LoRA (r=16, α=32, q/k/v/o), lr 3e-4. Eşik: doğrulama kümesinde **recall ≥ %85** koşuluyla precision'ı
en yüksek yapan değer ({{thr.threshold}}; koşul sağlandı mı: {{thr.met_min_recall}}).

## 6. Bulgular
### 6.1 Belirsizlik tespiti (test kümesi)
| Model | Precision | Recall | F1 | Yanlış-pozitif oranı (gereksiz soru) |
|---|---|---|---|---|
| DeBERTa fp32 (PyTorch) | {{det.overall.precision}} | {{det.overall.recall}} | {{det.overall.f1}} | {{det.overall.false_positive_rate}} |
| Önceki çalışma: DistilRoBERTa (farklı bölme, metin bazlı; yalnızca muğlak sınıf) | 0.715 | 0.782 | 0.747 | — |
| DeBERTa ONNX INT8 | {{det_int8.overall.precision}} | {{det_int8.overall.recall}} | {{det_int8.overall.f1}} | {{det_int8.overall.false_positive_rate}} |

Önceki çalışma satırı `models/deberta-detector/test_metrics.txt` dosyasındaki ölçümdür (doğruluk 0.697); bölme ve veri birleşimi farklı olduğundan doğrudan karşılaştırma yalnızca yön gösterir.

Confusion matrix: `results/detector_confusion_torch.png` · Kayıp grafiği: `results/detector_loss.png`.
Recall hedefi (≥ %85) karşılandı mı: {{det.recall_target_met}}.

### 6.2 Soru üretim kalitesi (test kümesi, çoklu referans)
| Model | BLEU-4 | ROUGE-L | BERTScore-F1 |
|---|---|---|---|
| FLAN-T5 + LoRA (PyTorch) | {{gen.bleu4}} | {{gen.rougeL}} | {{gen.bertscore_f1}} |
| FLAN-T5 ONNX INT8 | {{gen_int8.bleu4}} | {{gen_int8.rougeL}} | {{gen_int8.bertscore_f1}} |

### 6.3 Ablasyon: standart LLM vs. SocraticQA (AmbigQA test, simüle kullanıcı)
Muğlak sorularda doğruluk — Baseline: %{{abl.ambiguous_questions.baseline_accuracy_%}} · SocraticQA: %{{abl.ambiguous_questions.socratic_accuracy_%}}
Muğlak sorularda yanlış ama kendinden emin yanıt — Baseline: %{{abl.ambiguous_questions.baseline_wrong_confident_%}} · SocraticQA: %{{abl.ambiguous_questions.socratic_wrong_confident_%}}
Net sorularda gereksiz netleştirme oranı: %{{abl.clear_questions.unnecessary_clarification_rate_%}}
Tam tablo: `results/ablation.md`. Doğruluk, altın cevabın yanıt metninde geçip geçmediğine bakan kaba bir ölçüttür.

### 6.4 CPU gecikmesi
Dedektör + soru üretici (bir netleştirme turu), medyan: {{bench.clarify_round_ms_median}} ms · < 1 sn hedefi: {{bench.target_under_1s_met}}

## 7. Açıklanabilirlik
Streamlit arayüzü dedektörün son katman dikkat ağırlıklarını ([CLS] satırı, kafa ortalaması) kelime düzeyinde renklendirir.
Dikkat ağırlıkları kesin bir nedensellik kanıtı değildir; yalnızca sezgisel bir göstergedir.

## 8. Sınırlılıklar
- ClariQ küçüktür (237 konu, yalnızca 29'u net); dedektör ağırlıklı olarak AmbigQA ile öğrenir. İki veri kaynağının alan/stil farkı (NQ soruları vs. arama sorguları) genellemeyi etkileyebilir.
- Netleşmiş bağlam artırımı sentetiktir; "geçmiş var ⇒ net" kısayolunu öğrenme riski vardır. Gerçek diyalog verisiyle doğrulanmalıdır.
- Soru üretici 2. turda ek eğitim görmemiştir; tekrarı önlemek için çeşitli adaylardan benzemeyen seçilir.
- Sentezleyici 1.7B parametrelidir; "halüsinasyon %0" iddiası ölçülemez. Ölçülen, yanlış-ama-emin yanıt oranıdır ve sıfır beklenmemelidir.
- Modeller İngilizcedir; Türkçe girdi için çok dilli model gerekir.

## 9. Sonuç
_(Kendi bulgularınıza göre yazın.)_

## Kaynaklar
- Min et al., 2020. *AmbigQA: Answering Ambiguous Open-domain Questions.* EMNLP.
- Aliannejadi et al., 2021. *ConvAI3: Generating Clarifying Questions for Open-Domain Dialogue Systems (ClariQ).*
- He et al., 2021. *DeBERTaV3.* · Chung et al., 2022. *Scaling Instruction-Finetuned Language Models (FLAN-T5).*
- Hu et al., 2021. *LoRA.* · Allal et al., 2025. *SmolLM2.*
