#!/usr/bin/env bash
# Tek komutla uçtan uca eğitim (Mac, Apple Silicon MPS):
#   cd ~/Desktop/SocraticQA-AI && bash scripts/train_all_mac.sh
# Kesilirse aynı komutu tekrar çalıştırın: eğitim son checkpoint'ten (her 200 adım) devam eder.
set -euo pipefail
cd "$(dirname "$0")/.."
if   [ -d venv ];  then source venv/bin/activate
elif [ -d .venv ]; then source .venv/bin/activate
else echo "venv bulunamadı: önce 'bash scripts/setup_mac.sh'"; exit 1; fi

mkdir -p results
LOG="results/train_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
T0=$(date +%s)
step() { echo; echo "=================== $1  [$(( ($(date +%s)-T0)/60 )) dk geçti]"; }

step "1/7 paketler (llama-cpp-python hariç; eğitim için gerekmez)"
grep -v -E '^(llama-cpp-python|torchvision|torchaudio|#)' requirements.txt | grep -v '^$' > /tmp/req_train.txt
pip install -q -r /tmp/req_train.txt

step "2/7 testler"
python -m pytest -q tests || echo "[uyarı] bazı testler başarısız; eğitim yine de sürüyor"

step "3/7 veri hazırlama (gerçek AmbigQA + ClariQ)"
python -m socraticqa.data_prep --no-download

step "4/7 duman testi (hızlı, ayrı checkpoint klasörü; hatayı uzun eğitimden önce yakalar)"
Q=$(mktemp -d)
python -m socraticqa.train_detector --quick --ckpt-dir "$Q/d"
python -m socraticqa.train_generator --quick --ckpt-dir "$Q/g"

step "5/7 dedektör: microsoft/deberta-v3-small eğitimi + test değerlendirmesi"
python -m socraticqa.train_detector
python -m socraticqa.evaluate_detector

step "6/7 soru üretici: flan-t5-base + LoRA eğitimi + test değerlendirmesi"
python -m socraticqa.train_generator
python -m socraticqa.evaluate_generator --limit 300

step "7/7 gecikme ölçümü ve rapor tablosu"
python -m socraticqa.benchmark --runs 20 || true
python -m socraticqa.make_report || true

step "BİTTİ. Sonuçlar: results/  ·  Günlük: $LOG"
