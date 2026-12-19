#!/usr/bin/env bash
# Uçtan uca: veri -> eğitim -> değerlendirme -> ONNX/INT8 -> ablasyon. (GPU yoksa Colab önerilir.)
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || source .venv/bin/activate 2>/dev/null || true
python -m socraticqa.data_prep
python -m socraticqa.train_detector
python -m socraticqa.evaluate_detector
python -m socraticqa.train_generator
python -m socraticqa.evaluate_generator
# ONNX/INT8 (requirements-onnx.txt gerekir; transformers 5.x ile çalışmaz -> Colab'da yapın):
# python -m socraticqa.export_onnx && python -m socraticqa.evaluate_detector --backend onnx
python -m socraticqa.benchmark
python -m socraticqa.fetch_models
python -m socraticqa.ablation --n 100
python -m socraticqa.make_report
