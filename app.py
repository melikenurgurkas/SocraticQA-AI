"""SocraticQA-AI Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
Ortam:  SOCRATIC_MODE=mock (modelsiz demo) | SOCRATIC_API_URL=http://localhost:8000 (API'ye bağlan)
"""
from __future__ import annotations

import html
import os

import streamlit as st

from socraticqa.attention import explain, make_explainer
from socraticqa.config import load_config
from socraticqa.inference import load_backends
from socraticqa.pipeline import SessionStore, SocraticPipeline
from socraticqa.text_utils import history_to_text

st.set_page_config(page_title="SocraticQA-AI", page_icon="🧭", layout="wide")


class LocalEngine:
    def __init__(self, mode: str):
        self.cfg = load_config()
        self.b = load_backends(self.cfg, mode)
        self.pipe = SocraticPipeline(self.b, max_rounds=self.cfg["dialog"]["max_clarify_rounds"])
        self.sessions = SessionStore()
        self.explainer = make_explainer(self.cfg, self.b)

    def info(self) -> dict:
        return {**self.b.info, "threshold": self.pipe.threshold, "max_rounds": self.pipe.max_rounds, "mock": self.b.is_mock}

    def chat(self, sid, msg):
        return self.pipe.step(self.sessions.get(sid), msg)

    def explain(self, query, history):
        return explain(self.explainer, query, history_to_text(history))


class RemoteEngine:
    def __init__(self, url: str):
        import requests

        self.r, self.url = requests, url.rstrip("/")

    def info(self) -> dict:
        h = self.r.get(f"{self.url}/health", timeout=10).json()
        return {**h["backends"], "threshold": h["threshold"], "max_rounds": h["max_rounds"], "mock": h["mock"]}

    def chat(self, sid, msg):
        return self.r.post(f"{self.url}/chat", json={"message": msg, "session_id": sid}, timeout=300).json()

    def explain(self, query, history):
        body = {"text": query, "history": [{"question": q, "answer": a} for q, a in history]}
        return self.r.post(f"{self.url}/explain", json=body, timeout=60).json()["tokens"]


@st.cache_resource(show_spinner="Modeller yükleniyor ...")
def get_engine(mode: str, api: str):
    return RemoteEngine(api) if api else LocalEngine(mode)


def heat(tokens: list[dict]) -> str:
    spans = []
    for t in tokens:
        w = max(0.0, min(1.0, t["weight"]))
        spans.append(f'<span style="background:rgba(255,99,71,{0.08 + 0.75 * w:.2f});padding:2px 5px;margin:1px;'
                     f'border-radius:4px;display:inline-block">{html.escape(t["token"])}</span>')
    return " ".join(spans)


engine = get_engine(os.environ.get("SOCRATIC_MODE", "auto"), os.environ.get("SOCRATIC_API_URL", ""))
info = engine.info()

for k, v in (("messages", []), ("sid", None), ("query", None), ("history", []), ("pending", None), ("last", None)):
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.title("🧭 SocraticQA-AI")
    st.caption("Belirsizlik duyarlı Sokratik diyalog ajanı")
    if info["mock"]:
        st.warning("DEMO modu: eğitilmiş modeller/LLM bulunamadı; sezgisel sahte bileşenler kullanılıyor.", icon="⚠️")
    st.markdown(f"**Dedektör:** `{info['detector']}`  \n**Soru üretici:** `{info['generator']}`  \n**Sentezleyici:** `{info['synth']}`")
    st.markdown(f"**Eşik:** {info['threshold']:.2f} · **Maks. tur:** {info['max_rounds']}")
    for w in info.get("warnings", []):
        st.caption("• " + w)
    if st.button("Yeni konuşma", use_container_width=True):
        for k in ("messages", "sid", "query", "history", "pending", "last"):
            st.session_state[k] = [] if k in ("messages", "history") else None
        st.rerun()

st.header("Sokratik Diyalog")
col_chat, col_diag = st.columns([3, 2])

with col_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    prompt = st.chat_input("Bir soru sorun (ör. How fast is a jaguar?)")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        if st.session_state.pending is None:
            st.session_state.query, st.session_state.history, st.session_state.sid = prompt, [], None
        else:
            st.session_state.history.append((st.session_state.pending, prompt))
        with st.spinner("Düşünüyor ..."):
            r = engine.chat(st.session_state.sid, prompt)
        st.session_state.sid = r["session_id"]
        st.session_state.last = r
        if r["action"] == "clarify":
            st.session_state.pending = r["message"]
            st.session_state.messages.append({"role": "assistant", "content": f"🤔 **Netleştirme sorusu ({r['round']}/{r['max_rounds']}):** {r['message']}"})
        else:
            st.session_state.pending = None
            txt = r["message"]
            if r.get("cutoff"):
                txt = ("⚠️ Hâlâ muğlak; en olası iki senaryoya göre yanıtlıyorum:\n\n" + txt)
            st.session_state.messages.append({"role": "assistant", "content": txt})
        st.rerun()

with col_diag:
    st.subheader("Tanı paneli")
    r = st.session_state.last
    if r:
        st.metric("Belirsizlik skoru", f"{r['score']:.2f}", delta=f"eşik {r['threshold']:.2f}", delta_color="off")
        st.progress(min(1.0, max(0.0, r["score"])))
        st.write("**Karar:** " + ("muğlak → soru sor" if r["score"] >= r["threshold"] else "yeterince net → yanıtla"))
        st.write(f"**Tur:** {r['round']}/{r['max_rounds']}")
        if st.session_state.query:
            st.markdown("**Dikkat haritası** (modelin muğlak bulduğu kelimeler)")
            try:
                toks = engine.explain(st.session_state.query, st.session_state.history)
                st.markdown(heat(toks), unsafe_allow_html=True)
                if info["detector"].startswith("onnx") and all(t["weight"] == 0 for t in toks):
                    st.caption("ONNX dedektöründe dikkat çıkışı yok; models/detector/hf mevcutsa otomatik kullanılır.")
            except Exception as e:  # noqa: BLE001
                st.caption(f"Dikkat haritası üretilemedi: {e}")
        if r.get("scenarios"):
            st.markdown("**Sert kesme senaryoları:**")
            for s in r["scenarios"]:
                st.markdown(f"- {s}")
    else:
        st.info("Bir soru sorduğunuzda belirsizlik skoru ve dikkat haritası burada görünür.")
