"""IFEval through Inspect's real task and checker, with a few stand-in prompts instead of the download.
No API calls. mock answers "The answer is 12." and mock2 "The answer is 36."."""

import importlib

import pytest
from inspect_ai.dataset import MemoryDataset

from modeleval import compare as cmp
from modeleval import run as runner
from modeleval.analysis.records import load_run
from modeleval.settings import SettingsError, resolve
from modeleval.tasks import ifeval_setup

NO_COMMA, LOWER, WORD = "punctuation:no_comma", "change_case:english_lowercase", "keywords:existence"
PROMPTS = [
    ([NO_COMMA], [{}]),                                   # both follow it
    ([NO_COMMA, LOWER], [{}, {}]),                        # both follow one of two: wrong
    ([NO_COMMA, WORD], [{}, {"keywords": ["12"]}]),       # only mock follows both
    ([WORD], [{"keywords": ["36"]}]),                     # only mock2
    ([WORD], [{"keywords": ["12"]}]),                     # only mock
]


@pytest.fixture
def offline(monkeypatch):
    evaluation = importlib.import_module("instruction_following_eval.evaluation")
    monkeypatch.setattr(evaluation, "ensure_nltk_resource", lambda: None)
    task_file = importlib.import_module("inspect_evals.ifeval.ifeval")
    records = [{"key": i, "prompt": f"Prompt {i}", "instruction_id_list": ids, "kwargs": kwargs}
               for i, (ids, kwargs) in enumerate(PROMPTS)]
    monkeypatch.setattr(task_file, "hf_dataset",
                        lambda sample_fields, **kwargs: MemoryDataset([sample_fields(r) for r in records], name="fake"))


def test_a_prompt_is_right_only_if_every_instruction_is_followed(offline, monkeypatch, tmp_path):
    monkeypatch.setattr(ifeval_setup, "prepare", lambda: None)
    path, rows = runner.run(resolve("suites/ifeval_smoke.yaml", ["models=mock,mock2"]), display="none", runs_dir=tmp_path)
    assert {r["model"]: r["accuracy"] for r in rows} == {"mock": pytest.approx(0.6), "mock2": pytest.approx(0.4)}
    c = cmp.compare(load_run(path))
    assert [r["accuracy"] for r in c["results"]] == [pytest.approx(0.6), pytest.approx(0.4)]    # same as Inspect's
    (pair,) = c["comparisons"]
    assert (pair["baseline_better"], pair["candidate_better"]) == (2, 1) and pair["p"] == 1.0


def test_missing_data_stops_the_run_before_anything_is_created(offline, monkeypatch, tmp_path):
    def no_data(text):
        raise LookupError("punkt_tab")
    monkeypatch.setattr(importlib.import_module("instruction_following_eval.instructions_util"), "count_sentences", no_data)
    with pytest.raises(SettingsError, match="punkt_tab"):
        runner.run(resolve("suites/ifeval_smoke.yaml", ["models=mock"]), display="none", runs_dir=tmp_path)
    assert not list(tmp_path.iterdir())
