"""Settings: precedence (command line > suite > defaults) and validation. No API calls."""

import pytest
import yaml

from modeleval.settings import RUN_DEFAULTS, SettingsError, resolve

SMOKE = "suites/smoke.yaml"


def suite(tmp_path, **content):
    p = tmp_path / "suite.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "models": ["mock"], "benchmarks": {"selftest": {}}, **content}))
    return p


def test_smoke_suite_resolves_with_its_own_settings():
    s = resolve(SMOKE)
    assert [m.name for m in s.models] == ["haiku", "sonnet"]
    assert s.run["limit"] == 50 and s.run["sample_seed"] == 42
    assert s.benchmarks == {"gsm8k": {"fewshot": 0}}       # zero-shot stated explicitly


def test_defaults_fill_what_the_suite_leaves_out(tmp_path):
    s = resolve(suite(tmp_path))
    assert s.run == RUN_DEFAULTS


def test_command_line_beats_suite_beats_defaults():
    s = resolve(SMOKE, ["limit=10", "models=haiku", "gsm8k.fewshot=5", "epochs=2"])
    assert s.run["limit"] == 10 and s.run["epochs"] == 2 and s.run["sample_seed"] == 42
    assert [m.name for m in s.models] == ["haiku"]
    assert s.benchmarks["gsm8k"]["fewshot"] == 5
    assert s.overrides == ["limit=10", "models=haiku", "gsm8k.fewshot=5", "epochs=2"]


def test_limit_can_be_lifted_to_the_whole_benchmark():
    assert resolve(SMOKE, ["limit=null"]).run["limit"] is None


@pytest.mark.parametrize("override, message", [
    ("limt=10", "Did you mean 'limit'"),
    ("models=haiku,sonet", "Did you mean 'sonnet'"),
    ("gsm8k.fewshots=5", "Did you mean 'fewshot'"),
    ("gsm8kk.fewshot=5", "isn't in this suite"),
    ("limit=ten", "must be int"),
    ("limit=0", "1 or more"),
    ("epochs", "key=value"),
])
def test_bad_overrides_fail_with_a_helpful_message(override, message):
    with pytest.raises(SettingsError, match=message):
        resolve(SMOKE, [override])


@pytest.mark.parametrize("content, message", [
    ({"defualts": {}}, "Did you mean 'defaults'"),
    ({"defaults": {"sample_sed": 1}}, "Did you mean 'sample_seed'"),
    ({"benchmarks": {"gsm8": {}}}, "Did you mean 'gsm8k'"),
    ({"benchmarks": {"gsm8k": {"few_shot": 0}}}, "Did you mean 'fewshot'"),
    ({"models": []}, "No models chosen"),
])
def test_bad_suite_files_fail_with_a_helpful_message(tmp_path, content, message):
    with pytest.raises(SettingsError, match=message):
        resolve(suite(tmp_path, **content))


def test_missing_suite_file():
    with pytest.raises(SettingsError, match="not found"):
        resolve("suites/nope.yaml")


def test_settings_are_saved_as_plain_data():
    d = resolve(SMOKE, ["limit=3"]).to_dict()
    assert d["run"]["limit"] == 3 and d["models"][0]["id"] == "anthropic/claude-haiku-5-5"
