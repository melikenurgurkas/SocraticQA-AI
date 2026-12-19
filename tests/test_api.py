import os, sys
os.environ["SOCRATIC_MODE"] = "mock"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from fastapi.testclient import TestClient
from socraticqa.api import app


def test_endpoints():
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["mock"] is True
        d = c.post("/detect", json={"text": "How fast is a jaguar?"}).json()
        assert {"p_ambiguous", "ambiguous", "threshold"} <= d.keys()
        q = c.post("/clarify", json={"text": "jaguar", "n": 2}).json()["questions"]
        assert len(q) == 2
        g = c.post("/generate", json={"text": "tell me about it"}).json()
        assert g["refused"] is True
        g2 = c.post("/generate", json={"text": "tell me about it", "guard": False}).json()
        assert g2["answer"]
        r1 = c.post("/chat", json={"message": "tell me about it"}).json()
        assert r1["action"] == "clarify"
        r2 = c.post("/chat", json={"message": "the movie from 1999 about a hacker", "session_id": r1["session_id"]}).json()
        assert r2["action"] == "answer"
        assert c.post("/explain", json={"text": "tell me about it"}).json()["tokens"]
        assert c.delete(f"/session/{r1['session_id']}").status_code == 200
