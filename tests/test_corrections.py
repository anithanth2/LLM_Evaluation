"""The corrected GSM8K score. No API calls."""

import importlib

import pytest
from inspect_ai.dataset import MemoryDataset

from modeleval import compare as cmp
from modeleval import run as runner
from modeleval import scripted_model
from modeleval.analysis.corrections import corrected_scores
from modeleval.analysis.records import load_run
from modeleval.settings import resolve


@pytest.mark.parametrize("answer, target, right", [
    ("6/12 = 50%.\n\nANSWER: 50%", "50", True),            # the real case from the smoke run
    ("ANSWER: 50 %", "50", True),
    (r"ANSWER: 50\%", "50", True),
    ("ANSWER: 50", "50", True),                             # answers without a percent sign score as before
    ("ANSWER: $1,200", "1200", True),
    ("ANSWER: 40%", "50", False),
    ("ANSWER: 0.5", "50", False),
    ("6 hours of soccer.\n\nANSWER: 50%", "6", False),      # the bug can also turn a wrong answer right
])
def test_percent_answers(answer, target, right):
    assert corrected_scores("gsm8k", [(answer, target)]) == [right]


def test_benchmarks_without_a_bug_have_no_second_score():
    assert corrected_scores("mmlu_pro", [("ANSWER: A", "A")]) is None


def test_compare_reports_both_scores(monkeypatch, tmp_path):
    task_file = importlib.import_module("inspect_evals.gsm8k.gsm8k")
    records = [{"question": f"Question {i}?", "answer": "working #### 50"} for i in range(4)]
    monkeypatch.setattr(task_file, "hf_dataset",
                        lambda sample_fields, **kwargs: MemoryDataset([sample_fields(r) for r in records], name="fake"))
    monkeypatch.setitem(scripted_model.ANSWERS, "selftest", "6 hours is 50%.\n\nANSWER: 50%")
    path, _ = runner.run(resolve("suites/smoke.yaml", ["models=mock,mock2"]), display="none", runs_dir=tmp_path)
    c = cmp.compare(load_run(path))
    assert {(r["benchmark"], r["model"]): r["accuracy"] for r in c["results"]} == {
        ("gsm8k", "mock"): 0, ("gsm8k", "mock2"): 0, ("gsm8k_fixed", "mock"): 1, ("gsm8k_fixed", "mock2"): 0}
    assert [p["benchmark"] for p in c["comparisons"]] == ["gsm8k", "gsm8k_fixed"]
    assert any("4 answers changed to right, 0 to wrong" in n for n in c["notes"])
    assert "gsm8k_fixed" in cmp.report(c)
    twice = cmp.compare(load_run(path), load_run(path))                     # and across two runs
    assert [p["benchmark"] for p in twice["comparisons"]] == ["gsm8k", "gsm8k_fixed"] * 2
