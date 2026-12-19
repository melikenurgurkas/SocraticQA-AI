#!/usr/bin/env bash
# İsteğe bağlı: ablasyon deneyi (standart LLM vs SocraticQA). SmolLM2-1.7B'yi (~3.4 GB) indirir.
#   bash scripts/ablation_mac.sh [N]     # N: muğlak ve net soru sayısı (varsayılan 40)
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 SOCRATIC_SYNTH=transformers
python -m socraticqa.ablation --n "${1:-40}" 2>&1 | tee results/ablation_run.log
