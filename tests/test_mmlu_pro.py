"""MMLU-Pro through Inspect's real task, with a stand-in dataset instead of the download. No API calls."""

import importlib
import random

import pytest
from inspect_ai.dataset import MemoryDataset

from modeleval import compare as cmp
from modeleval import run as runner
from modeleval.analysis.records import load_run
from modeleval.settings import SettingsError, resolve

SUITE = "suites/mmlu_pro_smoke.yaml"


@pytest.fixture
def fake_download(monkeypatch):
    task_file = importlib.import_module("inspect_evals.mmlu_pro.mmlu_pro")    # the module, not the task of the same name

    def hf_dataset(path, split, sample_fields, shuffle=False, **kwargs):
        records = [{"question": f"Question {i}?", "options": ["yes", "no", "maybe"], "answer": "B", "question_id": i,
                    "cot_content": "", "category": "Math"} for i in range(200)]
        if shuffle:
            random.SystemRandom().shuffle(records)       # like the real one: a different order every time
        return MemoryDataset([sample_fields(r) for r in records], name="fake")
    monkeypatch.setattr(task_file, "hf_dataset", hf_dataset)


def test_both_models_and_a_second_run_get_the_same_questions(fake_download, tmp_path):
    settings = resolve(SUITE, ["models=mock,mock2", "limit=10"])
    runs = [load_run(runner.run(settings, display="none", runs_dir=tmp_path)[0]) for _ in range(2)]
    asked = [set(r.questions) for run in runs for r in run.results.values()]
    assert len(asked) == 4 and len(asked[0]) == 10 and all(a == asked[0] for a in asked)
    assert asked[0] != set(range(10))                    # still a random sample, not just the first 10
    assert cmp.compare(runs[0])["comparisons"][0]["unpaired_questions"] == 0


def test_the_unseeded_shuffle_is_off_recorded_and_locked():
    assert resolve(SUITE).to_dict()["benchmarks"]["mmlu_pro"] == {"fewshot": 0, "shuffle": False}
    with pytest.raises(SettingsError, match="no parameter 'shuffle'"):
        resolve(SUITE, ["mmlu_pro.shuffle=true"])
