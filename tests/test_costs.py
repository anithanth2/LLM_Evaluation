"""The dry-run cost estimate. No API calls."""

import pytest

from modeleval import costs
from modeleval.benchmarks import BENCHMARKS
from modeleval.settings import resolve


def test_estimate_is_questions_times_tokens_times_price():
    s = resolve("suites/smoke.yaml")                       # 50 GSM8K questions, haiku + sonnet
    rows = {r["model"]: r for r in costs.estimate(s)}
    b = BENCHMARKS["gsm8k"]
    haiku = 50 * (b.est_input_tokens * 0.10 + b.est_output_tokens * 0.50) / 1e6
    sonnet = 50 * (b.est_input_tokens * 2.00 + b.est_output_tokens * 10.00) / 1e6
    assert rows["haiku"]["estimated_usd"] == pytest.approx(haiku)
    assert rows["sonnet"]["estimated_usd"] == pytest.approx(sonnet)


def test_epochs_multiply_the_estimate():
    one = costs.estimate(resolve("suites/smoke.yaml", ["models=haiku"]))[0]["estimated_usd"]
    three = costs.estimate(resolve("suites/smoke.yaml", ["models=haiku", "epochs=3"]))[0]["estimated_usd"]
    assert three == pytest.approx(3 * one)


def test_no_limit_means_the_whole_benchmark():
    row = costs.estimate(resolve("suites/smoke.yaml", ["limit=null"]))[0]
    assert row["questions"] == 1319 and row["estimated_usd"] > 0
    assert costs.estimate(resolve("suites/smoke.yaml", ["limit=5000"]))[0]["questions"] == 1319      # no more than there are


def test_the_final_plan_has_one_suite_per_benchmark():
    plan = [resolve(f"suites/full/{name}.yaml") for name in ("gsm8k", "mmlu_pro", "ifeval", "xstest")]
    assert [list(s.benchmarks) for s in plan] == [["gsm8k"], ["mmlu_pro"], ["ifeval"], ["xstest"]]
    assert [costs.estimate(s)[0]["questions"] for s in plan] == [1319, 1000, 541, 250]
    assert all([m.name for m in s.models] == ["haiku", "sonnet"] and s.run["epochs"] == 1 for s in plan)
