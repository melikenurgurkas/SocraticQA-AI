import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from socraticqa.config import load_config
from socraticqa.inference import load_backends
from socraticqa.pipeline import Session, SocraticPipeline


def pipe():
    return SocraticPipeline(load_backends(load_config(), "mock"), max_rounds=2)


def test_clear_question_answers_directly():
    p, s = pipe(), Session()
    r = p.step(s, "What is the capital city of the country France located in western Europe?")
    assert r["action"] == "answer" and not r["cutoff"]


def test_ambiguous_asks_then_answers_after_clarification():
    p, s = pipe(), Session()
    r = p.step(s, "Tell me about it")
    assert r["action"] == "clarify" and r["round"] == 1 and r["message"].endswith("?")
    r = p.step(s, "I mean the jaguar the animal living in the Amazon rainforest")
    assert r["action"] == "answer"


class AlwaysAmbiguous:
    kind = "stub"
    threshold = 0.5

    def predict(self, q, h=""):
        return 0.99


def stub_pipe():
    b = load_backends(load_config(), "mock")
    b.detector = AlwaysAmbiguous()
    return SocraticPipeline(b, max_rounds=2)


def test_hard_cutoff_after_two_rounds():
    p, s = stub_pipe(), Session()
    assert p.step(s, "jaguar speed?")["action"] == "clarify"
    assert p.step(s, "dunno")["action"] == "clarify"
    r = p.step(s, "still dunno")
    assert r["action"] == "answer" and r["cutoff"] and len(r["scenarios"]) == 2 and s.rounds == 2


def test_second_question_differs_from_first():
    p, s = stub_pipe(), Session()
    q1 = p.step(s, "mercury")["message"]
    q2 = p.step(s, "not sure")["message"]
    assert q1 != q2


def test_generate_guard_refuses_when_ambiguous():
    p = pipe()
    r = p.generate("tell me about it")
    assert r["refused"] and r["answer"] is None
