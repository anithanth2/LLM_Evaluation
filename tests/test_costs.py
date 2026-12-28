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


def test_no_limit_means_unknown_cost_not_zero():
    row = costs.estimate(resolve("suites/smoke.yaml", ["limit=null"]))[0]
    assert row["estimated_usd"] is None and "unknown" in costs.format_usd(None)
