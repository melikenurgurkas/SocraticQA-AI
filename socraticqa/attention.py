"""Açıklanabilirlik: dedektörün hangi kelimeleri muğlak bulduğunu dikkat ağırlıklarıyla gösterir."""
from __future__ import annotations

import re

from .inference import PRONOUNS, VAGUE, HFDetector, MockDetector


def _merge_subwords(tokens: list[str], weights: list[float]) -> list[dict]:
    """SentencePiece ('▁' öneki, DeBERTa/T5) ve WordPiece ('##' eki, BERT) alt kelimelerini kelimeye birleştirir."""
    sp = any(t.startswith("▁") for t in tokens)
    words: list[dict] = []
    for t, w in zip(tokens, weights):
        new = (t.startswith("▁") if sp else not t.startswith("##")) or not words
        piece = t.lstrip("▁") if sp else t.removeprefix("##")
        if new:
            words.append({"token": piece, "weight": float(w)})
        else:
            words[-1]["token"] += piece
            words[-1]["weight"] += float(w)
    return [x for x in words if x["token"]]


def _normalize(ws: list[dict]) -> list[dict]:
    m = max((x["weight"] for x in ws), default=0.0)
    for x in ws:
        x["weight"] = x["weight"] / m if m > 0 else 0.0
    return ws


def explain(detector, query: str, history_text: str = "") -> list[dict]:
    """[{token, weight(0-1)}] — yalnızca sorgu kelimeleri için."""
    if isinstance(detector, HFDetector) and detector.kind == "torch":
        import torch

        enc = detector.tok(query, history_text or None, truncation=True, max_length=detector.max_length, return_tensors="pt")
        with torch.inference_mode():
            out = detector.model(**{k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")},
                                 output_attentions=True)
        if not out.attentions:   # bazı uygulamalar dikkat döndürmez
            return [{"token": w, "weight": 0.0} for w in query.split()]
        att = out.attentions[-1][0].mean(0)[0]            # son katman, kafa ortalaması, [CLS] satırı
        seq = enc.sequence_ids(0)
        toks = detector.tok.convert_ids_to_tokens(enc["input_ids"][0])
        keep = [i for i, s in enumerate(seq) if s == 0]
        return _normalize(_merge_subwords([toks[i] for i in keep], [att[i].item() for i in keep]))
    if isinstance(detector, HFDetector):  # ONNX: dikkat çıkışı yok -> yalnızca torch modeli ile mümkün
        return [{"token": w, "weight": 0.0} for w in query.split()]
    # Mock sezgisel ağırlıklar
    ws = []
    for w in query.split():
        c = re.sub(r"\W", "", w.lower())
        ws.append({"token": w, "weight": 1.0 if c in PRONOUNS | VAGUE else 0.3})
    return ws


def make_explainer(cfg: dict, backends):
    """Dikkat haritası torch modeliyle çıkarılır; ana dedektör ONNX ise yanındaki HF modeli ayrıca yüklenir."""
    from .config import path_of

    det = backends.detector
    if isinstance(det, HFDetector) and det.kind != "torch":
        hf = path_of(cfg, "models") / "detector" / "hf"
        if hf.exists():
            return HFDetector(hf, onnx=False, max_length=cfg["detector"]["max_length"])
    return det
