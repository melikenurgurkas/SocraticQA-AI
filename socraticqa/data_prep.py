"""Veri hazırlama: ClariQ + AmbigQA -> dedektör ve soru üretici veri setleri.

Çalıştırma:  python -m socraticqa.data_prep [--no-download] [--clariq-only]

Çıktılar (data/processed):
  detector_{train,val,test}.jsonl   {id, group, source, text, history, label, aug}
  generator_{train,val,test}.jsonl  {id, group, source, text, src, tgt}
  ablation_test.jsonl               AmbigQA test öğeleri (ablasyon deneyi için)
  stats.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import load_config, path_of
from .text_utils import generator_source, normalize_question

CLARIQ_URL = "https://raw.githubusercontent.com/aliannejadi/ClariQ/master/data/{}.tsv"
AMBIGQA_ZIP = "https://nlp.cs.washington.edu/ambigqa/data/ambignq_light.zip"
NO_QUESTION_ID = "Q00001"  # ClariQ: "soru sorma" seçeneği


# --------------------------------------------------------------------------- ClariQ
def ensure_clariq(raw_dir: Path, download: bool = True) -> list[Path]:
    d = raw_dir / "clariq"
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for name in ("train", "dev"):
        p = d / f"{name}.tsv"
        if not p.exists():
            if not download:
                raise FileNotFoundError(f"{p} yok ve --no-download verildi")
            print(f"[clariq] indiriliyor: {name}.tsv")
            urllib.request.urlretrieve(CLARIQ_URL.format(name), p)
        files.append(p)
    return files


def load_clariq(raw_dir: Path, download: bool = True) -> dict[str, dict]:
    """Konu bazlı gruplar: {group: {request, need, qas:[(question, answer)]}}"""
    topics: dict[str, dict] = {}
    for p in ensure_clariq(raw_dir, download):
        src = p.stem
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quotechar='"'):
                key = f"clariq-{src}-{row['topic_id']}"
                t = topics.setdefault(
                    key,
                    {"request": row["initial_request"].strip(), "need": int(row["clarification_need"]), "qas": {}},
                )
                if row["question_id"] == NO_QUESTION_ID:
                    continue
                q = row["question"].strip()
                a = (row.get("answer") or "").strip()
                if q and q not in t["qas"]:
                    t["qas"][q] = a
    for t in topics.values():
        t["qas"] = list(t["qas"].items())
    return topics


# --------------------------------------------------------------------------- AmbigQA
def _flat_answers(ans) -> list[str]:
    out: list[str] = []
    if isinstance(ans, str):
        return [ans]
    for a in ans or []:
        out.extend(_flat_answers(a))
    return out


def _normalize_official(ex: dict) -> dict:
    anns = ex.get("annotations", [])
    multi = [a for a in anns if a.get("type") == "multipleQAs"]
    single = [a for a in anns if a.get("type") == "singleAnswer"]
    pairs, answers = [], []
    if multi:
        for p in multi[0].get("qaPairs", []):
            pairs.append({"question": p["question"], "answers": _flat_answers(p.get("answer"))})
    if single:
        answers = _flat_answers(single[0].get("answer"))
    return {"id": str(ex["id"]), "question": ex["question"], "ambiguous": bool(multi), "pairs": pairs, "answers": answers}


def _normalize_hf(ex: dict) -> dict:
    ann = ex["annotations"]
    types = list(ann["type"])
    pairs, answers = [], []
    if "multipleQAs" in types:
        i = types.index("multipleQAs")
        qa = ann["qaPairs"][i]
        if isinstance(qa, dict):  # sözlük-liste biçimi
            qs, ans = qa["question"], qa["answer"]
            for q, a in zip(qs, ans):
                pairs.append({"question": q, "answers": _flat_answers(a)})
        else:
            for p in qa:
                pairs.append({"question": p["question"], "answers": _flat_answers(p["answer"])})
    if "singleAnswer" in types:
        answers = _flat_answers(ann["answer"][types.index("singleAnswer")])
    return {"id": str(ex["id"]), "question": ex["question"], "ambiguous": "multipleQAs" in types, "pairs": pairs, "answers": answers}


def load_ambigqa(raw_dir: Path, download: bool = True) -> list[dict] | None:
    """AmbigQA 'light' sürümünü yükler. Bulunamazsa None döner.

    Sıra: yerel dosyalar -> resmi zip -> Hugging Face datasets.
    Elle koymak için: data/raw/ambigqa/train_light.json ve dev_light.json
    (kaynak: https://nlp.cs.washington.edu/ambigqa/ -> ambignq_light.zip veya Kaggle'daki kopyalar)
    """
    d = raw_dir / "ambigqa"
    d.mkdir(parents=True, exist_ok=True)
    files = [d / "train_light.json", d / "dev_light.json"]
    if not all(f.exists() for f in files) and download:
        try:
            print("[ambigqa] resmi zip indiriliyor ...")
            data = urllib.request.urlopen(AMBIGQA_ZIP, timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name in z.namelist():
                    base = Path(name).name
                    if base in ("train_light.json", "dev_light.json"):
                        (d / base).write_bytes(z.read(name))
        except Exception as e:  # noqa: BLE001
            print(f"[ambigqa] zip indirilemedi ({e}); Hugging Face deneniyor ...")
    if all(f.exists() for f in files):
        items = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                items.extend(_normalize_official(ex) for ex in json.load(fh))
        return items
    if download:
        try:
            from datasets import load_dataset

            ds = load_dataset("sewon/ambig_qa", "light")
            items = []
            for split in ds:
                items.extend(_normalize_hf(ex) for ex in ds[split])
            return items
        except Exception as e:  # noqa: BLE001
            print(f"[ambigqa] Hugging Face'ten de alınamadı: {e}")
    return None


def build_ambig_question(pairs: list[dict]) -> str | None:
    opts, seen = [], set()
    for p in pairs:
        q = p["question"].strip().rstrip("?").strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            opts.append(q)
    if len(opts) < 2:
        return None
    opts = opts[:3]
    quoted = [f'"{o}"' for o in opts]
    return "Do you mean " + ", ".join(quoted[:-1]) + " or " + quoted[-1] + "?"


# --------------------------------------------------------------------------- bölme
def assign_splits(group_label: dict[str, int], ratios: list[float], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    out: dict[str, str] = {}
    for label in (0, 1):
        ids = sorted(g for g, l in group_label.items() if l == label)
        rng.shuffle(ids)
        n = len(ids)
        n_val = max(1, round(n * ratios[1])) if n >= 3 else 0
        n_test = max(1, round(n * ratios[2])) if n >= 3 else 0
        for i, g in enumerate(ids):
            out[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


# --------------------------------------------------------------------------- ana akış
def build(cfg: dict, download: bool = True, clariq_only: bool = False) -> dict:
    seed = cfg["seed"]
    rng = random.Random(seed)
    raw, out_dir = path_of(cfg, "data_raw"), path_of(cfg, "data_processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg = cfg["data"]

    det: list[dict] = []   # dedektör örnekleri
    gen: list[dict] = []   # üretici örnekleri
    abl: list[dict] = []   # ablasyon (AmbigQA)
    group_label: dict[str, int] = {}

    # ClariQ -------------------------------------------------------------
    clariq = load_clariq(raw, download)
    for g, t in clariq.items():
        label = 0 if t["need"] == 1 else 1
        group_label[g] = label
        det.append({"id": f"{g}-base", "group": g, "source": "clariq", "text": t["request"], "history": "", "label": label, "aug": False})
        if label == 1:
            qas = t["qas"][:]
            rng.shuffle(qas)
            for i, (q, _a) in enumerate(qas[: dcfg["max_questions_per_topic"]]):
                gen.append({"id": f"{g}-q{i}", "group": g, "source": "clariq", "text": t["request"],
                            "src": generator_source(t["request"]), "tgt": normalize_question(q)})
            if dcfg["resolved_augmentation"] and qas and rng.random() < dcfg["resolved_ratio"]:
                q, a = rng.choice(qas)
                if a:
                    det.append({"id": f"{g}-res", "group": g, "source": "clariq", "text": t["request"],
                                "history": f"Q: {normalize_question(q)} A: {a}", "label": 0, "aug": True})

    # AmbigQA ------------------------------------------------------------
    ambig = None if clariq_only else load_ambigqa(raw, download)
    if ambig is None:
        print("\n[UYARI] AmbigQA bulunamadı. Yalnızca ClariQ kullanılıyor: ~29 net / ~208 muğlak konu.\n"
              "        Sınıf dengesi ve örnek sayısı dedektör için yetersiz kalır. Çözüm:\n"
              "        data/raw/ambigqa/ içine train_light.json ve dev_light.json koyun (README 'Veri' bölümü).\n")
    else:
        for ex in ambig:
            g = f"ambigqa-{ex['id']}"
            if ex["ambiguous"]:
                tgt = build_ambig_question(ex["pairs"])
                if tgt is None:        # tek eşsiz yorum çıktıysa muğlak sayma
                    continue
                group_label[g] = 1
                det.append({"id": f"{g}-base", "group": g, "source": "ambigqa", "text": ex["question"], "history": "", "label": 1, "aug": False})
                gen.append({"id": f"{g}-q0", "group": g, "source": "ambigqa", "text": ex["question"],
                            "src": generator_source(ex["question"]), "tgt": tgt})
                if dcfg["resolved_augmentation"] and rng.random() < dcfg["resolved_ratio"]:
                    p = rng.choice(ex["pairs"])
                    det.append({"id": f"{g}-res", "group": g, "source": "ambigqa", "text": ex["question"],
                                "history": f"Q: Which one do you mean? A: {p['question']}", "label": 0, "aug": True})
                abl.append({"group": g, "question": ex["question"], "ambiguous": True, "pairs": ex["pairs"]})
            elif ex["answers"]:
                group_label[g] = 0
                det.append({"id": f"{g}-base", "group": g, "source": "ambigqa", "text": ex["question"], "history": "", "label": 0, "aug": False})
                abl.append({"group": g, "question": ex["question"], "ambiguous": False, "answers": ex["answers"]})

    splits = assign_splits(group_label, dcfg["split"], seed)

    stats: dict = {"ambigqa_available": ambig is not None, "groups": len(group_label)}
    for name, rows in (("detector", det), ("generator", gen)):
        for split in ("train", "val", "test"):
            sel = [r for r in rows if splits[r["group"]] == split]
            rng.shuffle(sel)
            with open(out_dir / f"{name}_{split}.jsonl", "w", encoding="utf-8") as f:
                for r in sel:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            c = Counter(r.get("label", "gen") for r in sel)
            stats[f"{name}_{split}"] = {"n": len(sel), "labels": {str(k): v for k, v in c.items()},
                                        "by_source": dict(Counter(r["source"] for r in sel))}
    abl_test = [r for r in abl if splits[r["group"]] == "test"]
    with open(out_dir / "ablation_test.jsonl", "w", encoding="utf-8") as f:
        for r in abl_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["ablation_test"] = {"n": len(abl_test), "ambiguous": sum(r["ambiguous"] for r in abl_test)}
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    return stats


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--clariq-only", action="store_true")
    a = ap.parse_args()
    stats = build(load_config(a.config), download=not a.no_download, clariq_only=a.clariq_only)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
