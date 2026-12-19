"""Modelleri ONNX'e çevirir ve INT8 dinamik kuantizasyon uygular (PRD Hafta 7).

python -m socraticqa.export_onnx [--only detector|generator]
Çıktı: models/detector/onnx_int8, models/generator/onnx_int8 (CPU'da kullanıma hazır)

Not: optimum sürümleri arasında seq2seq dışa aktarma/kuantizasyon API'si değişebilir. Bir adım
başarısız olursa hata açık yazılır ve sistem otomatik olarak PyTorch modeline geri döner.
"""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

from .config import load_config, path_of


def qconfig():
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    if platform.machine().lower() in ("arm64", "aarch64"):
        return AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    return AutoQuantizationConfig.avx2(is_static=False, per_channel=False)


def export_detector(models: Path) -> None:
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from transformers import AutoTokenizer

    src, fp32, int8 = models / "detector" / "hf", models / "detector" / "onnx", models / "detector" / "onnx_int8"
    model = ORTModelForSequenceClassification.from_pretrained(src, export=True)
    model.save_pretrained(fp32)
    AutoTokenizer.from_pretrained(src).save_pretrained(fp32)
    ORTQuantizer.from_pretrained(fp32).quantize(save_dir=int8, quantization_config=qconfig())
    AutoTokenizer.from_pretrained(src).save_pretrained(int8)
    for d in (fp32, int8):
        shutil.copy(src / "threshold.json", d / "threshold.json")
    print(f"[detector] ONNX fp32 -> {fp32}\n[detector] ONNX INT8 -> {int8}")


def export_generator(models: Path) -> None:
    from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTQuantizer
    from transformers import AutoTokenizer

    src, fp32, int8 = models / "generator" / "hf", models / "generator" / "onnx", models / "generator" / "onnx_int8"
    model = ORTModelForSeq2SeqLM.from_pretrained(src, export=True)
    model.save_pretrained(fp32)
    tok = AutoTokenizer.from_pretrained(src)
    tok.save_pretrained(fp32)
    int8.mkdir(parents=True, exist_ok=True)
    cfg = qconfig()
    for f in ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"):
        if (fp32 / f).exists():
            ORTQuantizer.from_pretrained(fp32, file_name=f).quantize(save_dir=int8, quantization_config=cfg)
    for extra in fp32.glob("*.json"):          # config / generation_config
        shutil.copy(extra, int8 / extra.name)
    for extra in fp32.glob("*.model"):         # sentencepiece
        shutil.copy(extra, int8 / extra.name)
    tok.save_pretrained(int8)
    print(f"[generator] ONNX fp32 -> {fp32}\n[generator] ONNX INT8 -> {int8}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", choices=["detector", "generator"], default=None)
    a = ap.parse_args()
    models = path_of(load_config(a.config), "models")
    if a.only in (None, "detector"):
        export_detector(models)
    if a.only in (None, "generator"):
        export_generator(models)
    print("\nDoğrulama için:\n  python -m socraticqa.evaluate_detector --backend onnx\n"
          "  python -m socraticqa.evaluate_generator --backend onnx --limit 100\n  python -m socraticqa.benchmark")


if __name__ == "__main__":
    main()
