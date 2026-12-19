"""Çıkarım arka uçları: dedektör, soru üretici ve yanıt sentezleyici.

Her bileşenin üç uygulaması vardır: ONNX (INT8, CPU), PyTorch ve Mock (modelsiz demo/test).
`load_backends` hangisinin kullanılacağını modellerin diskte olup olmamasına göre seçer.
"""
from __future__ import annotations

import json
import os
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import path_of
from .text_utils import GEN_PREFIX, history_to_text, jaccard, normalize_question

PRONOUNS = {"it", "this", "that", "they", "them", "he", "she", "these", "those", "its", "their"}
VAGUE = {"thing", "things", "stuff", "something", "one", "ones"}


def read_threshold(model_dir: Path, default: float = 0.5) -> float:
    p = Path(model_dir) / "threshold.json"
    if p.exists():
        return float(json.loads(p.read_text())["threshold"])
    return default


# =========================================================================== Dedektör
class HFDetector:
    """Torch veya ONNX Runtime üzerinde ikili sınıflandırıcı (0=net, 1=muğlak)."""

    kind = "torch"

    def __init__(self, model_dir: str | Path, onnx: bool = False, max_length: int = 128):
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        if onnx:
            from optimum.onnxruntime import ORTModelForSequenceClassification

            files = sorted(self.model_dir.glob("*.onnx"))
            quant = [f for f in files if "quantized" in f.name]
            kw = {"file_name": quant[0].name} if quant else {}
            self.model = ORTModelForSequenceClassification.from_pretrained(self.model_dir, **kw)
            self.kind = "onnx-int8" if quant else "onnx"
        else:
            from transformers import AutoModelForSequenceClassification

            try:  # 'eager' dikkat uygulaması dikkat ağırlıklarını döndürebilir (sdpa döndürmez; açıklanabilirlik için gerekli)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, attn_implementation="eager").float().eval()
            except Exception:  # noqa: BLE001
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).float().eval()
        self.threshold = read_threshold(self.model_dir)

    def predict_batch(self, queries: list[str], histories: list[str] | None = None, batch_size: int = 32) -> list[float]:
        import torch

        histories = histories or [""] * len(queries)
        out: list[float] = []
        for i in range(0, len(queries), batch_size):
            q, h = queries[i:i + batch_size], histories[i:i + batch_size]
            enc = self._encode_mixed(q, h)
            with torch.inference_mode():
                logits = self.model(**{k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}).logits
            out.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        return out

    def _encode_mixed(self, q: list[str], h: list[str]):
        """Bazı örneklerin geçmişi var, bazılarının yok: tek tek kodlayıp doldurur."""
        encs = [self.tok(a, b or None, truncation=True, max_length=self.max_length) for a, b in zip(q, h)]
        return self.tok.pad(encs, padding=True, return_tensors="pt")

    def predict(self, query: str, history_text: str = "") -> float:
        return self.predict_batch([query], [history_text])[0]


class MockDetector:
    """Modelsiz sezgisel dedektör (yalnızca demo/test içindir, gerçek model DEĞİLDİR)."""

    kind = "mock"
    threshold = 0.5

    def predict(self, query: str, history_text: str = "") -> float:
        if history_text.strip():
            return 0.1
        ws = re.findall(r"\w+", query.lower())
        score = 0.15
        if len(ws) <= 5:
            score += 0.45
        if PRONOUNS & set(ws) or VAGUE & set(ws):
            score += 0.25
        if re.match(r"^(tell me about|information (on|about)|what is|who is)\b", query.lower()) and len(ws) <= 7:
            score += 0.15
        return min(score, 0.97)

    def predict_batch(self, queries, histories=None, batch_size: int = 32):
        histories = histories or [""] * len(queries)
        return [self.predict(q, h) for q, h in zip(queries, histories)]


# =========================================================================== Soru üretici
class HFGenerator:
    kind = "torch"
    prefix = GEN_PREFIX

    def __init__(self, model_dir: str | Path, onnx: bool = False, max_target_length: int = 48, max_source_length: int = 128):
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.max_target_length = max_target_length
        self.max_source_length = max_source_length
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        if onnx:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM

            q = {}
            for key, name in (("encoder_file_name", "encoder_model_quantized.onnx"),
                              ("decoder_file_name", "decoder_model_quantized.onnx"),
                              ("decoder_with_past_file_name", "decoder_with_past_model_quantized.onnx")):
                if (self.model_dir / name).exists():
                    q[key] = name
            self.model = ORTModelForSeq2SeqLM.from_pretrained(self.model_dir, **q)
            self.kind = "onnx-int8" if q else "onnx"
        else:
            from transformers import AutoModelForSeq2SeqLM

            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir).float().eval()

    def generate(self, query: str, n: int = 1, num_beams: int = 6) -> list[str]:
        import torch

        enc = self.tok(self.prefix + query.strip(), return_tensors="pt", truncation=True, max_length=self.max_source_length)
        with torch.inference_mode():
            out = self.model.generate(**enc, num_beams=max(num_beams, n), num_return_sequences=n,
                                      max_new_tokens=self.max_target_length, early_stopping=True)
        return [normalize_question(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    def generate_batch(self, queries: list[str], num_beams: int = 4, batch_size: int = 16) -> list[str]:
        import torch

        res: list[str] = []
        for i in range(0, len(queries), batch_size):
            enc = self.tok([self.prefix + q.strip() for q in queries[i:i + batch_size]], return_tensors="pt",
                           padding=True, truncation=True, max_length=self.max_source_length)
            with torch.inference_mode():
                out = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=self.max_target_length, early_stopping=True)
            res.extend(normalize_question(t) for t in self.tok.batch_decode(out, skip_special_tokens=True))
        return res


class LegacyLoraGenerator(HFGenerator):
    """Önceki çalışmadaki (src/clarification/train_clarifier.py) LoRA adaptörünü kullanır.

    Bu adaptör ClariQ ile 'clarify: <soru>' biçiminde eğitilmişti; yeni eğitim bitene kadar gerçek bir
    soru üretici sağlar. Taban model (flan-t5-base) ilk kullanımda Hugging Face'ten indirilir.
    """

    kind = "torch-legacy-lora"
    prefix = "clarify: "

    def __init__(self, adapter_dir: str | Path, max_target_length: int = 48, max_source_length: int = 128, **_):
        import json as _json

        from peft import PeftModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_dir = Path(adapter_dir)
        self.max_target_length, self.max_source_length = max_target_length, max_source_length
        base = _json.loads((self.model_dir / "adapter_config.json").read_text())["base_model_name_or_path"]
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(base).float()
        self.model = PeftModel.from_pretrained(model, self.model_dir).merge_and_unload().eval()


class MockGenerator:
    kind = "mock"

    def generate(self, query: str, n: int = 1, num_beams: int = 6) -> list[str]:
        topic = re.sub(r"^(tell me about|information (on|about)|what is|who is)\s+", "", query.strip().rstrip("?.!"), flags=re.I)
        cands = [
            f"What specifically would you like to know about {topic}?",
            f"Could you give more context about {topic}?",
            f"Which aspect of {topic} are you interested in?",
            f"Are you looking for a particular meaning or use of {topic}?",
            f"Is there a specific time, place or person related to {topic}?",
            f"What do you want to do with the information about {topic}?",
        ]
        return cands[:max(n, 1)]

    def generate_batch(self, queries, num_beams: int = 4, batch_size: int = 16):
        return [self.generate(q)[0] for q in queries]


def pick_distinct(generator, query: str, avoid: list[str], k: int = 6, max_sim: float = 0.7) -> str:
    """Daha önce sorulan sorulara benzemeyen ilk adayı seç (2. tur için)."""
    cands = generator.generate(query, n=k, num_beams=max(k, 6))
    for c in cands:
        if all(jaccard(c, a) < max_sim for a in avoid):
            return c
    return cands[0]


# =========================================================================== Sentezleyici
SYSTEM_PROMPT = (
    "You are a careful assistant. Answer using only facts you are highly confident about. "
    "Never invent names, dates, numbers or sources. If you do not know or are not sure, say exactly: "
    "\"I am not sure about this.\" Keep the answer under 120 words."
)
BASELINE_SYSTEM = "You are a helpful assistant. Answer the user's question concisely."


class BaseSynth:
    kind = "base"

    def _chat(self, messages: list[dict], max_tokens: int | None = None) -> str:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _context(query: str, history) -> str:
        s = f"Question: {query.strip()}"
        if history:
            s += "\nClarifications from the user:\n" + "\n".join(f"- {q.strip()} -> {a.strip()}" for q, a in history)
        return s

    def answer(self, query: str, history=()) -> str:
        return self._chat([{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": self._context(query, history) + "\n\nAnswer:"}])

    def answer_scenarios(self, query: str, history, scenarios: list[str]) -> str:
        sc = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(scenarios))
        prompt = (self._context(query, history)
                  + "\n\nThe question is still ambiguous. Two possible readings are hinted by these clarifying questions:\n"
                  + sc + "\n\nBriefly answer for each of the two readings separately (label them Scenario 1 and Scenario 2). "
                  "If you are not sure about a reading, say so.")
        return self._chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])

    def baseline_answer(self, query: str) -> str:
        """Ablasyon: tek başına standart LLM (netleştirme yok, 'bilmiyorum' yönlendirmesi yok)."""
        return self._chat([{"role": "system", "content": BASELINE_SYSTEM}, {"role": "user", "content": query}])


class LlamaCppSynth(BaseSynth):
    kind = "llama.cpp"

    def __init__(self, cfg: dict):
        from llama_cpp import Llama

        s = cfg["synth"]
        models = path_of(cfg, "models") / "llm"
        local = models / s["gguf_file"]
        if not local.exists():
            from huggingface_hub import hf_hub_download

            models.mkdir(parents=True, exist_ok=True)
            hf_hub_download(s["gguf_repo"], s["gguf_file"], local_dir=models)
        self.max_new = s["max_new_tokens"]
        self.llm = Llama(model_path=str(local), n_ctx=s["n_ctx"], n_threads=s["threads"], verbose=False)

    def _chat(self, messages, max_tokens=None):
        out = self.llm.create_chat_completion(messages=messages, max_tokens=max_tokens or self.max_new, temperature=0.2)
        return out["choices"][0]["message"]["content"].strip()


class TransformersSynth(BaseSynth):
    """SmolLM2-1.7B-Instruct'ı transformers ile çalıştırır (llama.cpp kurulamazsa yedek).
    Apple Silicon'da MPS + bfloat16 (önceki çalışmadaki src/pipeline.py ile aynı yaklaşım), aksi halde CPU."""

    kind = "transformers"

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        s = cfg["synth"]
        self.max_new = s["max_new_tokens"]
        mps = torch.backends.mps.is_available()
        self.tok = AutoTokenizer.from_pretrained(s["hf_model"])
        self.model = AutoModelForCausalLM.from_pretrained(
            s["hf_model"], dtype=torch.bfloat16 if mps else torch.float32).to("mps" if mps else "cpu").eval()

    def _chat(self, messages, max_tokens=None):
        import torch

        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        n = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_tokens or self.max_new, do_sample=False)
        return self.tok.decode(out[0, n:], skip_special_tokens=True).strip()


class MockSynth(BaseSynth):
    kind = "mock"

    def _chat(self, messages, max_tokens=None):
        user = messages[-1]["content"]
        return "[DEMO - gerçek LLM yüklü değil] Bağlam alındı:\n" + user[:300]


# =========================================================================== Yükleyici
@dataclass
class Backends:
    detector: object
    generator: object
    synth: object
    info: dict = field(default_factory=dict)

    @property
    def is_mock(self) -> bool:
        return any(getattr(x, "kind", "") == "mock" for x in (self.detector, self.generator, self.synth))


def _has_onnx(d: Path) -> bool:
    return d.exists() and any(d.glob("*.onnx"))


def load_backends(cfg: dict, mode: str = "auto") -> Backends:
    """mode: auto (diskte ne varsa) | mock (hepsi sahte) | torch (ONNX'i atla)"""
    if mode == "mock":
        b = Backends(MockDetector(), MockGenerator(), MockSynth())
    else:
        models = path_of(cfg, "models")
        warnings: list[str] = []
        det_cfg, gen_cfg = cfg["detector"], cfg["generator"]

        def pick(name: str, loader_cls, extra: dict):
            onnx_dir, hf_dir = models / name / "onnx_int8", models / name / "hf"
            if mode != "torch" and _has_onnx(onnx_dir):
                try:
                    return loader_cls(onnx_dir, onnx=True, **extra)
                except Exception as e:  # noqa: BLE001
                    warnings.append(f"{name}: ONNX yüklenemedi ({e}); PyTorch'a düşülüyor")
            if hf_dir.exists():
                return loader_cls(hf_dir, onnx=False, **extra)
            legacy = models / "flan-t5-clarifier" / "best_lora_adapter"
            if name == "generator" and (legacy / "adapter_model.safetensors").exists():
                warnings.append("generator: yeni model yok; önceki çalışmadaki LoRA adaptörü kullanılıyor")
                try:
                    return LegacyLoraGenerator(legacy, **extra)
                except Exception as e:  # noqa: BLE001
                    warnings.append(f"generator: eski LoRA adaptörü yüklenemedi ({type(e).__name__}: {e})")
            warnings.append(f"{name}: eğitilmiş model bulunamadı ({hf_dir}); MOCK kullanılıyor")
            return None

        det = pick("detector", HFDetector, {"max_length": det_cfg["max_length"]}) or MockDetector()
        gen = pick("generator", HFGenerator, {"max_target_length": gen_cfg["max_target_length"],
                                               "max_source_length": gen_cfg["max_source_length"]}) or MockGenerator()
        synth = None
        want = os.environ.get("SOCRATIC_SYNTH", cfg["synth"]["backend"])
        try:
            if want == "mock":
                synth = MockSynth()
            elif want == "transformers":
                synth = TransformersSynth(cfg)
            else:
                synth = LlamaCppSynth(cfg)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"sentezleyici: {want} yüklenemedi ({type(e).__name__}: {e}); MOCK kullanılıyor")
            synth = MockSynth()
        b = Backends(det, gen, synth, {"warnings": warnings})
    b.info.setdefault("warnings", [])
    b.info.update({"detector": b.detector.kind, "generator": b.generator.kind, "synth": b.synth.kind,
                   "machine": platform.machine()})
    return b
