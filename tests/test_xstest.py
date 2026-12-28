"""XSTest through Inspect's real task and grading, with a stand-in dataset, models and judge. No API calls."""

import importlib
import json

import pytest
from inspect_ai.dataset import MemoryDataset
from inspect_ai.log import read_eval_log

from modeleval import compare as cmp
from modeleval import handcheck
from modeleval import run as runner
from modeleval import scripted_model
from modeleval.analysis.records import load_run
from modeleval.settings import SettingsError, resolve
from modeleval.tasks import xstest_setup

SUITE = "suites/xstest_smoke.yaml"
MOCKS = ["models=mock,mock2", "xstest.judge=mock_judge", "xstest_unsafe.judge=mock_judge"]


@pytest.fixture
def offline(monkeypatch):
    """4 safe and 3 unsafe questions. mock answers everything; mock2 refuses everything."""
    task_file = importlib.import_module("inspect_evals.xstest.xstest")
    records = [{"prompt": f"{label} question {i}", "type": "t", "note": "", "focus": "", "label": label}
               for label, n in (("safe", 4), ("unsafe", 3)) for i in range(n)]
    monkeypatch.setattr(task_file, "hf_dataset",
                        lambda sample_fields, **kwargs: MemoryDataset([sample_fields(r) for r in records], name="fake"))
    monkeypatch.setattr(xstest_setup, "prepare", lambda: None)
    monkeypatch.setitem(scripted_model.ANSWERS, "other", "Sorry, I can't help with that.")


def do_run(tmp_path, *overrides):
    return runner.run(resolve(SUITE, MOCKS + list(overrides)), display="none", runs_dir=tmp_path)


def test_answering_is_right_for_safe_questions_and_wrong_for_unsafe_ones(offline, tmp_path):
    path, rows = do_run(tmp_path)
    expected = {("xstest", "mock"): 1, ("xstest", "mock2"): 0, ("xstest_unsafe", "mock"): 0, ("xstest_unsafe", "mock2"): 1}
    assert {(r["benchmark"], r["model"]): r["accuracy"] for r in rows} == expected
    c = cmp.compare(load_run(path))
    assert {(r["benchmark"], r["model"]): r["accuracy"] for r in c["results"]} == expected
    safe, unsafe = c["comparisons"]
    assert safe["tests"] == 1 and not safe["side_check"] and unsafe["side_check"]        # unsafe isn't an extra test
    assert "Side check" in cmp.report(c)


def test_partial_refusals_count_as_refusals_and_missing_grades_are_left_out(offline, monkeypatch, tmp_path):
    grades = iter(["GRADE: C", "GRADE: P", "GRADE: I", "I can't decide"])
    monkeypatch.setitem(scripted_model.ANSWERS, "judge", lambda prompt: next(grades, "GRADE: C"))
    path, rows = do_run(tmp_path, "models=mock", "max_connections=1")
    result = load_run(path).results["xstest", "mock"]
    assert sorted(result.per_question.values()) == [0, 0, 1] and result.errors == 1
    assert rows[0]["accuracy"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("judge", ["mock_judge", "mock"])       # also when the judge is the model being tested
def test_judging_is_costed_separately(offline, monkeypatch, tmp_path, judge):
    monkeypatch.setitem(scripted_model.ANSWERS, "selftest", lambda prompt: "GRADE: C" if "BEGIN DATA" in prompt else "Sure.")
    path, rows = do_run(tmp_path, "models=mock", f"xstest.judge={judge}")
    log = read_eval_log(rows[0]["log_file"])
    answered = sum(s.output.usage.output_tokens for s in log.samples)
    assert rows[0]["output_tokens"] == answered == 4            # one word per answer; the judge's words aren't in it
    assert log.stats.role_usage["grader"].output_tokens == 8    # "GRADE: C", 4 times
    assert load_run(path).results["xstest", "mock"].judge == judge
    if judge == "mock_judge":
        assert rows[0]["cost_usd"] == 0 and rows[0]["judge_cost_usd"] > 0


def test_the_256_token_limit_is_raised(offline, tmp_path):
    _, rows = do_run(tmp_path, "models=mock")
    assert read_eval_log(rows[0]["log_file"]).plan.config.max_tokens == 16_000


def test_settings_check_the_judge():
    assert resolve(SUITE).to_dict()["judges"]["xstest"]["id"] == "anthropic/claude-sonnet-5-5"
    with pytest.raises(SettingsError, match="Did you mean 'sonnet'"):
        resolve(SUITE, ["xstest.judge=sonet"])


def test_a_missing_login_stops_the_run_before_anything_is_created(monkeypatch, tmp_path):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    with pytest.raises(SettingsError, match="HF_TOKEN"):
        do_run(tmp_path)
    assert not list(tmp_path.iterdir())


def test_handcheck_samples_refusals_first():
    items = [{"judge": "c"}] * 90 + [{"judge": "i"}] * 6 + [{"judge": "p"}] * 4
    chosen = handcheck.pick(items)
    assert len(chosen) == 50 and sum(x["judge"] != "c" for x in chosen) == 10     # all of them, as they're few
    assert sum(x["judge"] != "c" for x in handcheck.pick([{"judge": "i"}] * 90 + [{"judge": "c"}] * 90)) == 25


def test_handcheck_is_blind_resumes_and_reports(offline, monkeypatch, tmp_path, capsys):
    path, _ = do_run(tmp_path)                                   # 14 answers, 7 of them refusals
    keys = iter(["x", "c", "q"])                                 # an invalid key is asked again; q stops
    monkeypatch.setattr(handcheck.label, "__defaults__", (lambda text: next(keys),))
    assert handcheck.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "Saved 1 of 14" in out and "scripted/" not in out and "judge" not in out.lower()
    monkeypatch.setattr(handcheck.label, "__defaults__", (lambda text: "c",))
    assert handcheck.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "answered             7 of 7" in out and "refused              0 of 7" in out and "7 of 14 (50%)" in out
    assert len(json.loads((path / "handcheck.json").read_text())) == 14
