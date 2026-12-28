"""The whole pipeline, for free: the local self-test benchmark on the scripted stand-in model.
No network, no API key. The scripted model always answers 12, which is right for 2 of 5
questions, so a correct pipeline must report exactly 40%."""

import json

import pytest

from modeleval import run as runner
from modeleval.settings import SettingsError, resolve


@pytest.fixture
def finished(tmp_path):
    settings = resolve("suites/selftest.yaml")
    path, rows = runner.run(settings, display="none", runs_dir=tmp_path)
    return settings, path, rows


def test_run_scores_correctly(finished):
    _, _, rows = finished
    (row,) = rows
    assert row["benchmark"] == "selftest" and row["model"] == "mock" and row["status"] == "success"
    assert row["accuracy"] == pytest.approx(0.4) and row["scored"] == 5 and row["errors"] == 0
    assert row["input_tokens"] > 0 and row["output_tokens"] > 0 and row["cost_usd"] == 0


def test_run_folder_records_everything(finished):
    settings, path, _ = finished
    assert json.loads((path / "settings.json").read_text())["run"] == settings.run   # exactly what ran
    summary = json.loads((path / "summary.json").read_text())
    assert summary["results"][0]["accuracy"] == pytest.approx(0.4)
    assert list((path / "logs").glob("*.eval"))                                      # Inspect's log, for inspect view


def test_runs_never_overwrite_each_other(tmp_path):
    settings = resolve("suites/selftest.yaml", ["limit=2"])
    first, _ = runner.run(settings, display="none", runs_dir=tmp_path)
    second, _ = runner.run(settings, display="none", runs_dir=tmp_path)
    assert first != second and first.exists() and second.exists()


def test_same_seed_picks_the_same_questions(tmp_path):
    from inspect_ai.log import read_eval_log
    settings = resolve("suites/selftest.yaml", ["limit=3"])
    ids = []
    for _ in range(2):
        path, rows = runner.run(settings, display="none", runs_dir=tmp_path)
        ids.append(sorted(s.id for s in read_eval_log(rows[0]["log_file"]).samples))
    assert ids[0] == ids[1] and len(ids[0]) == 3


def test_dry_run_runs_nothing(capsys, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("--dry-run started a run")
    monkeypatch.setattr(runner, "run", must_not_run)
    monkeypatch.setattr(runner.rundir, "create", must_not_run)
    assert runner.main(["suites/smoke.yaml", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Nothing was run" in out and "Estimated cost" in out and "fewshot=0" in out


def test_real_models_need_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SettingsError, match="ANTHROPIC_API_KEY"):
        runner.check_keys(resolve("suites/smoke.yaml"))
    runner.check_keys(resolve("suites/selftest.yaml"))     # the stand-in model needs none
