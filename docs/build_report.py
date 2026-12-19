"""Tez biçimli raporu üretir:  python docs/build_report.py [--results results] [--github URL] ...

Şablon: docs/tez_template.tex. Tüm sayılar results/*.json dosyalarındaki gerçek ölçümlerden gelir;
eksik ölçüm varsa kapakta kırmızı TASLAK uyarısı basılır ve sayı uydurulmaz.
Çıktı: docs/Rapor.pdf (ve docs/build/Rapor.tex). Gereksinim: xelatex, Liberation yazı tipleri.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from socraticqa.config import load_config  # noqa: E402

MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]


def esc(s: str) -> str:
    out = []
    for ch in str(s):
        out.append({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}.get(ch, ch))
    return "".join(out)


def num(x, d=3) -> str:
    return "—" if x is None else f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1) -> str:
    return "—" if x is None else (f"{100 * x:.{d}f}".replace(".", ",") + r"\%")


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def metric_row(label: str, m: dict | None) -> str:
    if not m:
        return f"{label} & --- & --- & --- & --- & --- & --- \\\\\n"
    return (f"{label} & {m['n']} & {num(m['accuracy'])} & {num(m['precision'])} & {num(m['recall'])} & "
            f"{num(m['f1'])} & {num(m['false_positive_rate'])} \\\\\n")


def fig(path: Path, caption: str, label: str, width="0.62") -> str:
    if not path.exists():
        return f"\\textit{{({esc(caption)}: görsel bulunamadı)}}\n"
    return (f"\\begin{{figure}}[H]\\centering\\includegraphics[width={width}\\textwidth]{{{path.resolve()}}}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\\end{{figure}}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--name", default="Melike Nur Gürkaş")
    ap.add_argument("--no", default="232923047")
    ap.add_argument("--advisor", default="Dr. Öğr. Üyesi Kerem Gencer")
    ap.add_argument("--github", default="")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()

    cfg = load_config()
    res = Path(a.results)
    out = Path(a.out)
    build = out / "build"
    build.mkdir(parents=True, exist_ok=True)

    stats = load(ROOT / "data" / "processed" / "stats.json") or {}
    det = load(res / "detector_metrics_torch.json")
    det8 = load(res / "detector_metrics_onnx-int8.json")
    gen = load(res / "generator_metrics_torch.json")
    thr = load(res / "detector_threshold.json")
    bench = load(res / "benchmark.json")
    abl = load(res / "ablation.json")
    samples = []
    sp = res / "generator_samples_torch.jsonl"
    if sp.exists():
        samples = [json.loads(l) for l in sp.read_text().splitlines()[:6]]

    # ---- grafikler
    for logf, png, title in (("detector_train_log.json", "detector_loss.png", "Dedektör"),
                             ("generator_train_log.json", "generator_loss.png", "Soru üretici")):
        lp = res / logf
        if lp.exists() and not (res / png).exists() or (png == "generator_loss.png" and lp.exists()):
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            log = json.loads(lp.read_text())
            tr = [(x["step"], x["loss"]) for x in log if "loss" in x]
            ev = [(x["step"], x["eval_loss"]) for x in log if "eval_loss" in x]
            f, ax = plt.subplots(figsize=(5.5, 3.4))
            if tr:
                ax.plot(*zip(*tr), label="eğitim kaybı")
            if ev:
                ax.plot(*zip(*ev), label="doğrulama kaybı", marker="o")
            ax.set_xlabel("adım"); ax.set_ylabel("kayıp"); ax.set_title(title + " eğitim kaybı"); ax.legend()
            f.tight_layout(); f.savefig(res / png, dpi=170); plt.close(f)

    # ---- veri tablosu
    def drow(label, key):
        d = stats.get(key)
        if not d:
            return f"{label} & --- & --- & --- & --- & --- \\\\\n"
        lab = d["labels"]
        src = d["by_source"]
        net = lab.get("0", 0) if key.startswith("detector") else "---"
        mug = lab.get("1", 0) if key.startswith("detector") else "---"
        return f"{label} & {d['n']} & {net} & {mug} & {src.get('ambigqa', 0)} & {src.get('clariq', 0)} \\\\\n"

    table_dataset = ("\\begin{table}[H]\\centering\\small\n\\caption{İşlenmiş veri kümesinin bölümlere göre dağılımı "
                     "(dedektör: başlangıç soruları ve netleşmiş bağlamlar dâhil).}\\label{tab:data}\n"
                     "\\begin{tabular}{@{}lrrrrr@{}}\\toprule\nKüme & Örnek & Net & Muğlak & AmbigQA & ClariQ \\\\\\midrule\n"
                     + drow("Dedektör -- eğitim", "detector_train") + drow("Dedektör -- doğrulama", "detector_val")
                     + drow("Dedektör -- test", "detector_test") + "\\midrule\n"
                     + drow("Soru üretici -- eğitim", "generator_train") + drow("Soru üretici -- doğrulama", "generator_val")
                     + drow("Soru üretici -- test", "generator_test") + "\\bottomrule\\end{tabular}\\end{table}\n")
    ambig_total = "12.038" if stats.get("ambigqa_available") else "---"

    # ---- Bulgular
    B = []
    B.append("\\section{Veri Kümesi İstatistikleri}\n"
             f"Birleştirilen veri toplam {stats.get('groups', '---')} gruptan oluşmaktadır (Çizelge~\\ref{{tab:data}}). "
             "Bölme grup bazında ve sınıf dengeli yapıldığından bir sorunun örnekleri tek bir bölümde yer alır.\n")
    B.append("\\section{Belirsizlik Dedektörü}\n")
    if det:
        o = det["overall"]
        B.append(f"Karar eşiği doğrulama kümesinde {num(det['threshold'], 2)} olarak belirlenmiştir"
                 + (f" (doğrulamada muğlak sınıf duyarlılığı {num(thr['val_metrics']['recall'])}, duyarlılık koşulu "
                    f"{'sağlandı' if thr['met_min_recall'] else 'sağlanamadı'})" if thr else "")
                 + ". Test kümesi sonuçları Çizelge~\\ref{tab:det} ve Şekil~\\ref{fig:cm}'de verilmiştir. Pozitif sınıf ``muğlak''tır.\n\n")
        B.append("\\begin{table}[H]\\centering\\small\\caption{Dedektör test sonuçları (pozitif sınıf: muğlak; P: kesinlik, R: duyarlılık, YP: yanlış pozitif oranı).}\\label{tab:det}\n"
                 "\\begin{tabular}{@{}lrrrrrr@{}}\\toprule\nAltküme & $n$ & Doğruluk & P & R & F1 & YP \\\\\\midrule\n"
                 + metric_row("Tümü", o) + metric_row("Yalnızca başlangıç soruları", det.get("initial_queries"))
                 + metric_row("Netleşmiş bağlamlar", det.get("resolved_contexts"))
                 + metric_row("Kaynak: AmbigQA", det.get("source_ambigqa")) + metric_row("Kaynak: ClariQ", det.get("source_clariq"))
                 + (metric_row("ONNX INT8 -- tümü", det8["overall"]) if det8 else "")
                 + "\\bottomrule\\end{tabular}\\end{table}\n")
        B.append(f"Karışıklık matrisine göre {o['tp']} muğlak soru doğru yakalanmış, {o['fn']} muğlak soru kaçırılmış, "
                 f"{o['fp']} net soruya gereksiz yere netleştirme sorulmuş ve {o['tn']} net soru doğru biçimde doğrudan yanıtlanmıştır.\n")
        B.append(fig(res / "detector_confusion_torch.png", "Dedektör test karışıklık matrisi.", "fig:cm", "0.5"))
        B.append(fig(res / "detector_loss.png", "Dedektör eğitim ve doğrulama kaybı.", "fig:dloss", "0.6"))
    else:
        B.append("\\textit{Dedektör test ölçümleri bulunamadı.}\n")

    B.append("\\section{Netleştirme Sorusu Üretici}\n")
    if gen:
        B.append(f"Test kümesindeki {gen['n_contexts']} benzersiz başlangıç sorusu için, aynı soruya ait tüm referans soruları kullanan "
                 "çoklu referans düzeninde elde edilen sonuçlar Çizelge~\\ref{tab:gen}'de verilmiştir.\n\n"
                 "\\begin{table}[H]\\centering\\small\\caption{Soru üretici test sonuçları (çoklu referans).}\\label{tab:gen}\n"
                 "\\begin{tabular}{@{}lrrr@{}}\\toprule\nModel & BLEU-4 & ROUGE-L & BERTScore-F1 \\\\\\midrule\n"
                 f"FLAN-T5-base + LoRA (PyTorch) & {num(gen['bleu4'], 1)} & {num(gen['rougeL'], 1)} & "
                 f"{num(gen.get('bertscore_f1'), 1)} \\\\\n\\bottomrule\\end{{tabular}}\\end{{table}}\n")
        if samples:
            B.append("Örnek çıktılar Çizelge~\\ref{tab:samples}'de verilmiştir.\n\n"
                     "\\begin{table}[H]\\centering\\footnotesize\\caption{Test kümesinden örnek üretimler.}\\label{tab:samples}\n"
                     "\\begin{tabular}{@{}p{4cm}p{4.6cm}p{4.6cm}@{}}\\toprule\nSoru & Üretilen netleştirme & Referans (ilki) \\\\\\midrule\n"
                     + "".join(f"{esc(s['context'])} & {esc(s['generated'])} & {esc(s['references'][0])} \\\\\n" for s in samples[:5])
                     + "\\bottomrule\\end{tabular}\\end{table}\n")
        B.append(fig(res / "generator_loss.png", "Soru üretici eğitim ve doğrulama kaybı.", "fig:gloss", "0.6"))
    else:
        B.append("\\textit{Soru üretici test ölçümleri bulunamadı.}\n")

    B.append("\\section{CPU Gecikmesi}\n")
    if bench:
        B.append(f"Dedektör ve soru üreticinin bir netleştirme turu için medyan süresi {num(bench['clarify_round_ms_median'], 0)} ms "
                 f"(dedektör {num(bench['detector_ms_median'], 0)} ms, soru üretici {num(bench['generator_ms_median'], 0)} ms) olarak ölçülmüştür; "
                 f"1 saniye altı hedefi {'karşılanmıştır' if bench['target_under_1s_met'] else 'karşılanamamıştır'}. "
                 f"Ölçümde kullanılan arka uçlar: dedektör {esc(bench['backends'].get('detector'))}, soru üretici {esc(bench['backends'].get('generator'))}; "
                 "sentezleyici süresi dâhil değildir.\n")
    else:
        B.append("\\textit{Gecikme ölçümü bulunamadı.}\n")

    B.append("\\section{Ablasyon: Standart LLM ve SocraticQA}\n")
    if abl and not abl.get("mock"):
        am, cl = abl["ambiguous_questions"], abl["clear_questions"]
        B.append("Simüle kullanıcı düzeninde (bkz. Bölüm 3.10) elde edilen sonuçlar Çizelge~\\ref{tab:abl}'de verilmiştir.\n\n"
                 "\\begin{table}[H]\\centering\\small\\caption{Ablasyon sonuçları.}\\label{tab:abl}\n"
                 "\\begin{tabular}{@{}lrr@{}}\\toprule\nÖlçüt & Standart LLM & SocraticQA \\\\\\midrule\n"
                 f"Muğlak sorularda doğruluk ($n={am['n']}$) & \\%{num(am['baseline_accuracy_%'], 1)} & \\%{num(am['socratic_accuracy_%'], 1)} \\\\\n"
                 f"Muğlak: yanlış ama kendinden emin yanıt & \\%{num(am['baseline_wrong_confident_%'], 1)} & \\%{num(am['socratic_wrong_confident_%'], 1)} \\\\\n"
                 f"Muğlak: netleştirme sorma oranı & \\%0 & \\%{num(am['socratic_clarification_rate_%'], 1)} \\\\\n"
                 f"Net sorularda doğruluk ($n={cl['n']}$) & \\%{num(cl['baseline_accuracy_%'], 1)} & \\%{num(cl['socratic_accuracy_%'], 1)} \\\\\n"
                 f"Net: gereksiz netleştirme oranı & \\%0 & \\%{num(cl['unnecessary_clarification_rate_%'], 1)} \\\\\n"
                 "\\bottomrule\\end{tabular}\\end{table}\n"
                 "Doğruluk, altın yanıtın üretilen metinde geçmesine bakan kaba bir ölçüttür; ``yanlış ama kendinden emin yanıt'' oranı "
                 "halüsinasyonun kaba bir vekil ölçütüdür ve gerçek halüsinasyon oranı olarak yorumlanmamalıdır.\n")
    else:
        B.append("Ablasyon deneyi (standart LLM ile SocraticQA hattının karşılaştırılması) bu raporun hazırlandığı aşamada çalıştırılmamıştır; "
                 "gerekli betik (\\texttt{scripts/ablation\\_mac.sh}) depoda mevcuttur. Bu nedenle PRD'de hedeflenen ``halüsinasyon oranının "
                 "azaldığı'' iddiası bu çalışmada \\emph{ölçülmemiş} olup kanıtlanmış sayılmamalıdır.\n")

    # ---- Tartışma
    T = []
    if det:
        o = det["overall"]
        ok = det["recall_target_met"]
        T.append("\\section{Dedektör Sonuçlarının Değerlendirilmesi}\n"
                 f"Test kümesinde muğlak sınıf duyarlılığı {num(o['recall'])} olup PRD'de hedeflenen en az 0,85 değeri "
                 f"{'karşılanmıştır' if ok else 'karşılanamamıştır'}. Buna karşılık gereksiz soru sorma (yanlış pozitif) oranı {num(o['false_positive_rate'])} "
                 f"ve kesinlik {num(o['precision'])} düzeyindedir; yani duyarlılık hedefi, ek netleştirme soruları pahasına sağlanmaktadır. ")
        io, rc = det.get("initial_queries"), det.get("resolved_contexts")
        if io and rc:
            T.append(f"Yalnızca başlangıç sorularında F1 {num(io['f1'])}, duyarlılık {num(io['recall'])} iken netleşmiş bağlamlarda doğruluk {num(rc['accuracy'])} bulunmuştur; "
                     "netleşmiş bağlamlar tamamen ``net'' sınıfındadır, dolayısıyla bu altkümedeki başarı kısayol öğrenme riskinden bağımsız yorumlanmamalıdır. ")
        ac, cq = det.get("source_ambigqa"), det.get("source_clariq")
        if ac and cq:
            T.append(f"Kaynak bazında AmbigQA F1 değeri {num(ac['f1'])}, ClariQ F1 değeri {num(cq['f1'])} bulunmuştur; ClariQ test altkümesi yalnızca {cq['n']} örnek içerdiğinden bu karşılaştırma istatistiksel olarak zayıftır. ")
        T.append("Önceki çalışmanın (DistilRoBERTa, farklı bölme) muğlak sınıf duyarlılığı 0,782 idi; bölme ve veri birleşimi farklı olduğundan bu karşılaştırma yalnızca yön göstericidir.\n")
    if gen:
        T.append("\\section{Soru Üretici Sonuçlarının Değerlendirilmesi}\n"
                 f"BLEU-4 {num(gen['bleu4'], 1)}, ROUGE-L {num(gen['rougeL'], 1)}"
                 + (f", BERTScore-F1 {num(gen['bertscore_f1'], 1)}" if gen.get("bertscore_f1") is not None else "")
                 + " bulunmuştur. Netleştirme sorusu gibi çok sayıda geçerli çıktısı olan görevlerde sözcük örtüşmesine dayalı ölçütler (BLEU, ROUGE) "
                 "geçerli ama referansta bulunmayan soruları cezalandırdığından düşük çıkma eğilimindedir; AmbigQA'dan türetilen hedefler ayrıca şablonlu "
                 "(\\texttt{Do you mean ... or ...?}) olduğundan modelin bu kalıbı öğrenmesi örtüşme skorlarını yükseltebilir. Önceki çalışmadaki ROUGE-L (0,363) yalnızca ClariQ ve farklı bir "
                 "bölmeyle elde edildiğinden doğrudan karşılaştırılamaz. İnsan değerlendirmesi yapılmadığı için üretilen soruların gerçek yararlılığı bu çalışmada ölçülmemiştir.\n")
    if bench:
        T.append("\\section{Gecikme}\n"
                 f"Bir netleştirme turunun medyan gecikmesi {num(bench['clarify_round_ms_median'], 0)} ms'dir; bu, PRD'deki 1 saniye altı hedefi "
                 f"{'karşılamaktadır' if bench['target_under_1s_met'] else 'karşılamamaktadır'}. Ölçüm, bu çalışmada kullanılan arka uçlarla (PyTorch ya da ONNX) yapılmış olup nihai yanıt sentezi bu süreye dâhil değildir.\n")

    # ---- Özet ve sonuç
    ozet = abstr = sonuc = ""
    if det and gen:
        o = det["overall"]
        ozet = (f"Test kümesinde dedektör, muğlak sınıf için kesinlik {num(o['precision'])}, duyarlılık {num(o['recall'])} ve F1 {num(o['f1'])} değerlerine ulaşmıştır; "
                f"soru üretici BLEU-4 {num(gen['bleu4'], 1)} ve ROUGE-L {num(gen['rougeL'], 1)} elde etmiştir.")
        abstr = (f"On the held-out test split the detector reaches precision {num(o['precision'])}, recall {num(o['recall'])} and F1 {num(o['f1'])} on the ambiguous class; "
                 f"the question generator obtains BLEU-4 {num(gen['bleu4'], 1)} and ROUGE-L {num(gen['rougeL'], 1)}.")
        sonuc = ("Bu çalışmada, belirsizliği üretimden ayıran üç aşamalı, CPU üzerinde çalışabilen bir Sokratik diyalog sistemi tasarlanmış, uygulanmış ve test edilmiştir. "
                 f"Dedektör test kümesinde muğlak sınıf için {num(o['recall'])} duyarlılık ve {num(o['precision'])} kesinlik sağlamış, "
                 f"duyarlılık hedefi (0,85) {'karşılanmıştır' if det['recall_target_met'] else 'karşılanamamıştır'}. "
                 "Soru üretici ise AmbigQA ve ClariQ'dan öğrenilmiş netleştirme sorularını LoRA ile az sayıda eğitilebilir parametreyle üretmektedir. "
                 "Sistem, grup bazlı sızıntısız değerlendirme, iki turluk sert kesme, dikkat tabanlı açıklama ve REST/arayüz katmanlarıyla uçtan uca çalışır durumdadır. "
                 "Öte yandan sentezleyicinin doğruluğu ve ``sıfıra yakın halüsinasyon'' hedefi bu çalışmada "
                 + ("ablasyon deneyiyle sınırlı ölçüde sınanmıştır." if abl and not abl.get("mock") else "ölçülmemiştir ve doğrulanmış sayılmamalıdır.")
                 + " Elde edilen sonuçlar, muğlaklığın ayrı bir modelle tespit edilmesinin ve gerektiğinde soru sorulmasının pratik ve düşük maliyetli bir yaklaşım olduğunu göstermektedir; "
                   "ancak bunun halüsinasyonu tamamen ortadan kaldırdığı söylenemez.")
    else:
        sonuc = "(Sonuçlar bu taslakta henüz mevcut değil.)"

    missing = [n for n, v in (("dedektör", det), ("üretici", gen), ("gecikme", bench)) if not v]
    draft = ("{\\color{red}\\Large\\bfseries TASLAK --- eksik ölçümler: " + ", ".join(missing) + "}\\\\[6pt]\n") if missing else ""

    d = __import__("datetime").date.today()
    tokens = {
        "NAME": a.name, "NO": a.no, "ADVISOR": a.advisor, "DATE": f"{MONTHS[d.month - 1]} {d.year}",
        "GITHUB": (r"\url{" + a.github + "}") if a.github else r"{\color{red}[GitHub URL'si buraya eklenecek]}",
        "OZET_SONUC": ozet, "ABSTRACT_RESULT": abstr, "SONUC": sonuc,
        "TABLE_DATASET": table_dataset, "AMBIG_TOTAL": ambig_total,
        "BULGULAR": "\n".join(B), "TARTISMA": "\n".join(T) if T else "(Ölçümler tamamlandığında doldurulur.)",
        "LORA_R": cfg["generator"]["lora"]["r"], "LORA_ALPHA": cfg["generator"]["lora"]["alpha"],
        "LORA_DROP": str(cfg["generator"]["lora"]["dropout"]).replace(".", ","),
        "DET_MODEL": r"\texttt{deberta-v3-small}", "GEN_MODEL": r"\texttt{flan-t5-base}",
        "DET_EPOCHS": cfg["detector"]["epochs"], "GEN_EPOCHS": cfg["generator"]["epochs"],
        "DET_BS": cfg["detector"]["batch_size"], "GEN_BS": cfg["generator"]["batch_size"],
        "DET_LR": f"{cfg['detector']['lr']:.0e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") and f"${cfg['detector']['lr']:.1e}$".replace(".", ","),
        "GEN_LR": f"${cfg['generator']['lr']:.1e}$".replace(".", ","),
        "DET_ML": f"{cfg['detector']['max_length']} / ---", "GEN_ML": f"{cfg['generator']['max_source_length']} / {cfg['generator']['max_target_length']}",
        "DET_SAVE": cfg["detector"]["save_steps"], "GEN_SAVE": cfg["generator"]["save_steps"],
    }
    tex = (ROOT / "docs" / "tez_template.tex").read_text(encoding="utf-8")
    tex = tex.replace("\\begin{titlepage}\n\\centering\n", "\\begin{titlepage}\n\\centering\n@@DRAFT@@", 1)
    tokens["DRAFT"] = draft
    for k, v in tokens.items():
        tex = tex.replace(f"@@{k}@@", str(v))
    (build / "Rapor.tex").write_text(tex, encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "Rapor.tex"], cwd=build,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("xelatex başarısız")
    shutil.copy(build / "Rapor.pdf", out / "Rapor.pdf")
    print("Yazıldı:", out / "Rapor.pdf", "| eksik ölçümler:", missing or "yok")


if __name__ == "__main__":
    main()
