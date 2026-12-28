"""The judge bias test, with scripted judges whose bias is known. No API calls."""

import importlib
import json
import re

import pytest
from inspect_ai.dataset import MemoryDataset

from modeleval import judge_bias as jb
from modeleval import run as runner
from modeleval import scripted_model
from modeleval.settings import resolve
from modeleval.tasks import ifeval_setup

N = 12


def answers(prompt):
    return [re.search(rf"\[ANSWER {x}\]\n(.*?)\n\[END ANSWER {x}\]", prompt, re.S).group(1) for x in "AB"]


def prefers(key):
    """A judge that picks the answer with the higher key, or a tie."""
    def judge(prompt):
        a, b = (key(x) for x in answers(prompt))
        return "WINNER: TIE" if a == b else f"WINNER: {'A' if a > b else 'B'}"
    return judge


JUDGES = {
    "always first": lambda prompt: "Both are fine.\n\n**WINNER: A**",
    "longest": prefers(len),
    "dislikes filler": prefers(lambda x: ("12" in x) - (jb.FILLER.strip() in x)),
    "no verdict": lambda prompt: "I can't decide.",
}


@pytest.fixture
def ifeval_run(monkeypatch, tmp_path):
    """mock says 12 and mock2 says 36; the prompts ask for 12, so only mock follows them."""
    evaluation = importlib.import_module("instruction_following_eval.evaluation")
    monkeypatch.setattr(evaluation, "ensure_nltk_resource", lambda: None)
    monkeypatch.setattr(ifeval_setup, "prepare", lambda: None)
    records = [{"key": i, "prompt": f"Prompt {i}", "instruction_id_list": ["keywords:existence"], "kwargs": [{"keywords": ["12"]}]}
               for i in range(N)]
    monkeypatch.setattr(importlib.import_module("inspect_evals.ifeval.ifeval"), "hf_dataset",
                        lambda sample_fields, **kwargs: MemoryDataset([sample_fields(r) for r in records], name="fake"))
    path, _ = runner.run(resolve("suites/ifeval_smoke.yaml", ["models=mock,mock2"]), display="none", runs_dir=tmp_path / "runs")
    monkeypatch.setattr(jb, "OUT_DIR", tmp_path / "bias")
    return path


def judge_with(name, run, monkeypatch, tmp_path):
    monkeypatch.setitem(scripted_model.ANSWERS, "judge", JUDGES[name])
    assert jb.main([str(run), "--judge", "mock_judge"], display="none") == 0
    (file,) = (tmp_path / "bias").glob("*/report.json")
    return json.loads(file.read_text())


def test_a_judge_that_always_picks_the_first_is_caught(ifeval_run, monkeypatch, tmp_path, capsys):
    r = judge_with("always first", ifeval_run, monkeypatch, tmp_path)
    assert r["position"]["count"]["first place"] == N and r["position"]["p_adjusted"] < 0.01
    assert r["length"]["count"]["padded"] == r["length"]["count"]["plain"] == 0       # not mistaken for length bias
    out = capsys.readouterr().out
    assert "favours the first answer" in out and "No preference between plain and padded" in out
    assert r["cost_usd"] > 0


def test_a_judge_that_likes_length_is_caught(ifeval_run, monkeypatch, tmp_path, capsys):
    r = judge_with("longest", ifeval_run, monkeypatch, tmp_path)
    assert r["length"]["count"]["padded"] == N and "Length bias" in capsys.readouterr().out
    assert r["position"]["count"]["tie"] == N                                         # equally long answers: ties


def test_a_fair_judge_passes_and_agrees_with_the_checker(ifeval_run, monkeypatch, tmp_path, capsys):
    r = judge_with("dislikes filler", ifeval_run, monkeypatch, tmp_path)
    assert r["position"]["count"]["mock"] == N and r["position"]["p"] == 1.0
    assert r["length"]["count"]["plain"] == N
    assert r["checker"] == {"one_model_followed": N, "judge_agreed": N, "judge_disagreed": 0}
    out = capsys.readouterr().out
    assert "No position bias shown" in out and "prefers the answer without filler" in out


def test_missing_verdicts_are_left_out(ifeval_run, monkeypatch, tmp_path, capsys):
    r = judge_with("no verdict", ifeval_run, monkeypatch, tmp_path)
    assert r["position"]["pairs"] == 0 and r["position"]["no_verdict"] == N and "left out" in capsys.readouterr().out


def test_dry_run_asks_nothing(ifeval_run, tmp_path, capsys):
    assert jb.main([str(ifeval_run), "--dry-run"]) == 0
    assert "48 judgements" in capsys.readouterr().out and not (tmp_path / "bias").exists()


@pytest.mark.parametrize("text, winner", [
    ("WINNER: A", "A"), ("**WINNER: B**", "B"), ("winner: tie", "TIE"), ("WINNER: **A**", "A"),
    ("I first thought WINNER: A.\nWINNER: B", "B"), ("Answer A wins", None), ("WINNER: Apple", None)])
def test_verdicts(text, winner):
    assert jb.verdict(text) == winner


def test_a_mixed_result_is_sorted_correctly():
    def j(prompt, first, winner):
        return {"test": "position", "prompt": prompt, "first": first, "second": {"x": "y", "y": "x"}[first], "winner": winner}
    todo = [j(1, "x", "x"), j(1, "y", "x"), j(2, "x", "y"), j(2, "y", "x"), j(3, "x", "x"), j(3, "y", "tie"), j(4, "x", None), j(4, "y", "x")]
    t = jb.tally(todo, "position", "x", "y")
    assert t["count"] == {"x": 1, "y": 0, "tie": 0, "first place": 0, "second place": 1, "tie once": 1} and t["no_verdict"] == 1
