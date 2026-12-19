"""İki kademeli Sokratik diyalog hattı + oturum bağlam yöneticisi."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .inference import Backends, pick_distinct
from .text_utils import history_to_text


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    query: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)
    asked: list[str] = field(default_factory=list)
    pending_question: str | None = None
    rounds: int = 0
    done: bool = False
    last_score: float | None = None

    def reset(self) -> None:
        self.__init__(id=self.id)  # type: ignore[misc]


class SocraticPipeline:
    def __init__(self, backends: Backends, threshold: float | None = None, max_rounds: int = 2):
        self.b = backends
        self.threshold = threshold if threshold is not None else getattr(backends.detector, "threshold", 0.5)
        self.max_rounds = max_rounds

    # ----- bileşen uç noktaları (API'nin /detect, /clarify, /generate'i bunları kullanır)
    def detect(self, query: str, history=()) -> dict:
        p = self.b.detector.predict(query, history_to_text(list(history)))
        return {"p_ambiguous": p, "ambiguous": p >= self.threshold, "threshold": self.threshold}

    def clarify(self, query: str, history=(), n: int = 1) -> list[str]:
        if n == 1:
            return [pick_distinct(self.b.generator, query, [q for q, _ in history])]
        return self.b.generator.generate(query, n=n)

    def generate(self, query: str, history=(), guard: bool = True) -> dict:
        if guard:
            d = self.detect(query, history)
            if d["ambiguous"]:
                return {"answer": None, "refused": True, "reason": "Girdi hâlâ muğlak; önce netleştirme gerekli.", **d}
        return {"answer": self.b.synth.answer(query, history), "refused": False}

    # ----- diyalog
    def step(self, s: Session, message: str) -> dict:
        """Kullanıcı mesajını işler; {'action': 'clarify'|'answer', ...} döner."""
        message = message.strip()
        if s.done or s.query is None:
            s.reset()
            s.query = message
        elif s.pending_question is not None:
            s.history.append((s.pending_question, message))
            s.pending_question = None
        else:  # beklenmedik durum: yeni sorgu say
            s.reset()
            s.query = message

        d = self.detect(s.query, s.history)
        s.last_score = d["p_ambiguous"]
        base = {"session_id": s.id, "score": d["p_ambiguous"], "threshold": self.threshold,
                "round": s.rounds, "max_rounds": self.max_rounds}

        if not d["ambiguous"]:
            s.done = True
            return {**base, "action": "answer", "cutoff": False,
                    "message": self.b.synth.answer(s.query, s.history)}

        if s.rounds < self.max_rounds:
            q = pick_distinct(self.b.generator, s.query, s.asked)
            s.asked.append(q)
            s.pending_question = q
            s.rounds += 1
            return {**base, "round": s.rounds, "action": "clarify", "message": q}

        # Sert kesme: iki tur sonra hâlâ muğlak -> en olası iki senaryoyu sırala
        cands = self.b.generator.generate(s.query, n=4)
        scen, seen = [], []
        for c in cands:
            if all(c != x for x in seen):
                seen.append(c)
                scen.append(c)
            if len(scen) == 2:
                break
        while len(scen) < 2:
            scen.append(scen[0])
        s.done = True
        return {**base, "action": "answer", "cutoff": True, "scenarios": scen,
                "message": self.b.synth.answer_scenarios(s.query, s.history, scen)}


class SessionStore:
    def __init__(self) -> None:
        self._s: dict[str, Session] = {}

    def get(self, sid: str | None) -> Session:
        if sid and sid in self._s:
            return self._s[sid]
        s = Session()
        self._s[s.id] = s
        return s

    def drop(self, sid: str) -> bool:
        return self._s.pop(sid, None) is not None
