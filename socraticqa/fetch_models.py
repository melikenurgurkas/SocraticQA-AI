"""Yanıt sentezleyici (SmolLM2-1.7B Q4_K_M GGUF) dosyasını indirir (~1.1 GB).

python -m socraticqa.fetch_models
"""
from __future__ import annotations

from huggingface_hub import hf_hub_download

from .config import load_config, path_of


def main() -> None:
    cfg = load_config()
    d = path_of(cfg, "models") / "llm"
    d.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(cfg["synth"]["gguf_repo"], cfg["synth"]["gguf_file"], local_dir=d)
    print("İndirildi:", p)


if __name__ == "__main__":
    main()
