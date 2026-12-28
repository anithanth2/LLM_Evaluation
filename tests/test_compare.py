"""Comparison, for free, on real Inspect logs from the two scripted models.
mock always answers 12 (right on q1 and q5); mock2 always answers 36 (right on q3)."""

import json

import pytest

from modeleval import compare as cmp
from modeleval import run as runner
from modeleval.analysis.records import AnalysisError, ModelResult, load_run
from modeleval.settings import resolve


def do_run(tmp_path, *overrides):
    path, _ = runner.run(resolve("suites/selftest.yaml", list(overrides)), display="none", runs_dir=tmp_path)
    return path


def result(scores, model="m", text="question"):
    return ModelResult("b", model, scores=dict(enumerate(scores)), questions={i: f"{text} {i}" for i in range(len(scores))})


def test_two_models_in_one_run(tmp_path, capsys):
    path = do_run(tmp_path, "models=mock,mock2")
    assert cmp.main([str(path)]) == 0
    saved = json.loads((path / "comparison.json").read_text())
    assert [r["model"] for r in saved["results"]] == ["mock", "mock2"]       # suite order, baseline first
    by_model = {r["model"]: r for r in saved["results"]}
    assert by_model["mock"]["accuracy"] == pytest.approx(0.4) and by_model["mock2"]["accuracy"] == pytest.approx(0.2)
    (pair,) = saved["comparisons"]
    assert (pair["baseline"], pair["candidate"]) == ("mock", "mock2")
    assert pair["difference"] == pytest.approx(-0.2) and pair["questions"] == 5
    assert (pair["baseline_better"], pair["candidate_better"], pair["p"]) == (2, 1, 1.0)
    assert not pair["significant"] and pair["few_disagreements"]
    out = capsys.readouterr().out
    assert "Not shown to be real" in out and "Caution" in out


def test_two_runs_of_the_same_model(tmp_path):
    a, b = load_run(do_run(tmp_path)), load_run(do_run(tmp_path, "epochs=3"))
    c = cmp.compare(a, b)
    (pair,) = c["comparisons"]
    assert pair["difference"] == 0 and pair["test"] == "Sign-flip test"  # epochs > 1: no McNemar
    assert "epochs: 1 -> 3" in c["notes"][0]
    repeated = c["results"][1]
    assert repeated["questions"] == 5 and repeated["answers"] == 15      # repeats aren't extra questions
    assert repeated["interval_method"] == "bootstrap over questions"


def test_a_clear_difference_is_called_real():
    pair = cmp.compare_pair(result([[0]] * 12 + [[1]] * 20), result([[1]] * 32), "a", "b")
    assert pair["significant"] and pair["p"] < 0.001 and pair["interval"][0] > 0
    assert "b is better" in cmp.verdict(pair)


def test_only_questions_both_answered_are_paired():
    a, b = result([[1], [0], [1]]), result([[1], [1]])
    pair = cmp.compare_pair(a, b, "a", "b")
    assert pair["questions"] == 2 and pair["unpaired_questions"] == 1 and pair["difference"] == pytest.approx(0.5)


def test_same_id_but_different_question_is_refused():
    with pytest.raises(AnalysisError, match="different question"):
        cmp.compare_pair(result([[1]]), result([[1]], text="another"), "a", "b")


def test_not_a_run_folder(tmp_path, capsys):
    assert cmp.main([str(tmp_path)]) == 2
    assert "isn't a run folder" in capsys.readouterr().err


def pair(bench, wins, rescored_from=None):
    """b wins `wins` questions and loses none, of 50"""
    p = cmp.compare_pair(result([[0]] * wins + [[1]] * (50 - wins)), result([[1]] * 50), "a", "b")
    return {**p, "benchmark": bench, "rescored_from": rescored_from}


def test_a_lucky_looking_result_fails_as_one_of_three():
    pairs = [pair("gsm8k", 1), pair("mmlu_pro", 3), pair("ifeval", 6)]       # p = 1, 0.25, 0.03125
    assert pairs[2]["significant"]                                          # on its own it passes
    cmp.adjust_for_tests(pairs)
    assert [p["p_adjusted"] for p in pairs] == [1.0, 0.5, pytest.approx(0.09375)]
    assert not pairs[2]["significant"] and "not as one of 3" in cmp.verdict(pairs[2])


def test_a_corrected_score_is_not_an_extra_test():
    pairs = [pair("gsm8k", 6), pair("gsm8k_fixed", 7, rescored_from="gsm8k"), pair("ifeval", 1)]
    cmp.adjust_for_tests(pairs)
    assert [p["tests"] for p in pairs] == [2, 2, 2]
    assert pairs[0]["p_adjusted"] == pytest.approx(2 * 0.03125) and pairs[1]["p_adjusted"] == pytest.approx(2 * 0.015625)


def test_together_judges_several_runs_in_one_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cmp.rundir, "COMPARISONS_DIR", tmp_path / "comparisons")
    path = do_run(tmp_path / "runs", "models=mock,mock2")
    a, b = load_run(path), load_run(path)
    for r in b.results.values():
        r.benchmark = "another"
    c = cmp.compare_together([a, b])
    assert [p["tests"] for p in c["comparisons"]] == [2, 2] and "adjusted for 2 tests" in cmp.report(c)
    assert cmp.main(["--together", str(path)]) == 0 and len(list((tmp_path / "comparisons").glob("*.json"))) == 1
    assert cmp.main(["--together", str(path), str(path)]) == 2               # the same benchmark twice
    assert "more than one of these runs" in capsys.readouterr().err
