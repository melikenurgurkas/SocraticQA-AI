#!/usr/bin/env bash
# macOS / Linux kurulum:  bash scripts/setup_mac.sh
# Proje kökünde 'venv' (ya da .venv) varsa onu kullanır, yoksa 'venv' oluşturur.
set -euo pipefail
cd "$(dirname "$0")/.."
if   [ -d venv ];  then V=venv
elif [ -d .venv ]; then V=.venv
else V=venv; ${PYTHON:-python3} -m venv venv; fi
source "$V/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt || {
  echo "[uyarı] Tam kurulum başarısız (genelde llama-cpp-python derlemesi). llama-cpp-python olmadan deniyorum..."
  grep -v '^llama-cpp-python' requirements.txt > /tmp/req_nollama.txt
  pip install -r /tmp/req_nollama.txt
  echo "[bilgi] LLM için config'te synth.backend: transformers seçebilirsiniz."
}
python -m pytest -q tests
echo
echo "Kurulum tamam ($V). Modelsiz demo:   SOCRATIC_MODE=mock streamlit run app.py"
