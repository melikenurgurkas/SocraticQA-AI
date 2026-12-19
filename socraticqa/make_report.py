"""results/*.json dosyalarındaki gerçek ölçümleri docs/RAPOR_TEMPLATE.md içine yerleştirir -> docs/RAPOR.md

Ölçüm yoksa ilgili alan '—' olarak kalır; hiçbir sayı uydurulmaz.
python -m socraticqa.make_report
"""
from __future__ import annotations

import json
import re

from .config import ROOT, load_config, path_of


def _load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Evet" if v else "Hayır"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) <= 1.0 else f"{v:.1f}"
    return str(v)


def main() -> None:
    cfg = load_config()
    res = path_of(cfg, "results")
    data = path_of(cfg, "data_processed")
    ctx = {
        "stats": _load(data / "stats.json"),
        "det": _load(res / "detector_metrics_torch.json"),
        "det_int8": _load(res / "detector_metrics_onnx-int8.json"),
        "gen": _load(res / "generator_metrics_torch.json"),
        "gen_int8": _load(res / "generator_metrics_onnx-int8.json"),
        "abl": _load(res / "ablation.json"),
        "bench": _load(res / "benchmark.json"),
        "thr": _load(path_of(cfg, "models") / "detector" / "hf" / "threshold.json"),
    }
    tpl = (ROOT / "docs" / "RAPOR_TEMPLATE.md").read_text(encoding="utf-8")
    out = re.sub(r"\{\{([\w.\-%]+)\}\}", lambda m: fmt(_get(ctx, m.group(1))), tpl)
    (ROOT / "docs" / "RAPOR.md").write_text(out, encoding="utf-8")
    print("docs/RAPOR.md yazıldı. '—' kalan alanlar henüz ölçülmemiş deneylerdir.")


if __name__ == "__main__":
    main()
