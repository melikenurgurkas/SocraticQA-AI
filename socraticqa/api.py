"""FastAPI servis katmanı.  Çalıştırma:  uvicorn socraticqa.api:app --port 8000

Ortam değişkenleri: SOCRATIC_MODE=auto|mock|torch, SOCRATIC_CONFIG, SOCRATIC_MODELS_DIR
Uç noktalar: /detect  /clarify  /generate  (+ /chat, /explain, /health)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .attention import explain, make_explainer
from .config import load_config
from .inference import load_backends
from .pipeline import SessionStore, SocraticPipeline
from .text_utils import history_to_text


class Turn(BaseModel):
    question: str
    answer: str


class DetectIn(BaseModel):
    text: str = Field(min_length=1)
    history: list[Turn] = []


class ClarifyIn(DetectIn):
    n: int = Field(1, ge=1, le=5)


class GenerateIn(DetectIn):
    guard: bool = True   # True: muğlaksa yanıt üretmeyi reddet


class ChatIn(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None


class State:
    pass


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    b = load_backends(cfg, os.environ.get("SOCRATIC_MODE", "auto"))
    state.cfg, state.backends = cfg, b
    state.pipe = SocraticPipeline(b, max_rounds=cfg["dialog"]["max_clarify_rounds"])
    state.sessions = SessionStore()
    state.explainer = make_explainer(cfg, b)
    yield


app = FastAPI(title="SocraticQA-AI", version="2.0.0", lifespan=lifespan)


def _hist(h: list[Turn]) -> list[tuple[str, str]]:
    return [(t.question, t.answer) for t in h]


@app.get("/health")
def health():
    return {"status": "ok", "backends": state.backends.info, "mock": state.backends.is_mock,
            "threshold": state.pipe.threshold, "max_rounds": state.pipe.max_rounds}


@app.post("/detect")
def detect(x: DetectIn):
    return state.pipe.detect(x.text, _hist(x.history))


@app.post("/clarify")
def clarify(x: ClarifyIn):
    return {"questions": state.pipe.clarify(x.text, _hist(x.history), x.n)}


@app.post("/generate")
def generate(x: GenerateIn):
    return state.pipe.generate(x.text, _hist(x.history), x.guard)


@app.post("/chat")
def chat(x: ChatIn):
    s = state.sessions.get(x.session_id)
    return state.pipe.step(s, x.message)


@app.delete("/session/{sid}")
def drop_session(sid: str):
    if not state.sessions.drop(sid):
        raise HTTPException(404, "oturum yok")
    return {"deleted": sid}


@app.post("/explain")
def explain_ep(x: DetectIn):
    return {"tokens": explain(state.explainer, x.text, history_to_text(_hist(x.history)))}
