"""The statistics, checked against published or hand-computed values. No API calls."""

import pytest

from modeleval.analysis import stats


def test_wilson_matches_the_textbook_value():
    low, high = stats.wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4) and high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_at_the_ceiling_still_has_a_width():
    low, high = stats.wilson(50, 50)
    assert high == 1.0 and low == pytest.approx(0.9287, abs=1e-4)      # 50/50 doesn't prove 100%
    assert stats.wilson(0, 50)[0] == 0.0


@pytest.mark.parametrize("correct, n", [(1, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_impossible_counts(correct, n):
    with pytest.raises(ValueError):
        stats.wilson(correct, n)


@pytest.mark.parametrize("only_a, only_b, p", [
    (0, 0, 1.0),
    (3, 3, 1.0),
    (0, 5, 0.0625),            # 2 × (1/2)^5
    (0, 6, 0.03125),           # the smallest one-sided split that reaches p < 0.05
    (1, 9, 22 / 1024),         # 2 × (1 + 10) / 2^10
])
def test_mcnemar_exact_values(only_a, only_b, p):
    assert stats.mcnemar(only_a, only_b) == pytest.approx(p)
    assert stats.mcnemar(only_b, only_a) == pytest.approx(p)


def test_mcnemar_handles_large_counts():
    assert 0 < stats.mcnemar(900, 1100) < 0.001


def test_paired_bootstrap_agrees_with_theory():
    a = [1] * 700 + [0] * 100 + [1] * 50 + [0] * 150        # b wins 100, a wins 50, of 1000
    b = [1] * 700 + [1] * 100 + [0] * 50 + [0] * 150
    low, high = stats.paired_bootstrap(a, b)
    se = ((0.15 - 0.05**2) / 1000) ** 0.5
    assert low == pytest.approx(0.05 - 1.96 * se, abs=0.002)
    assert high == pytest.approx(0.05 + 1.96 * se, abs=0.002)
    assert stats.paired_bootstrap(a, b) == (low, high)      # fixed seed: same report every time


def test_paired_bootstrap_needs_matching_lengths():
    with pytest.raises(ValueError, match="line up"):
        stats.paired_bootstrap([1, 0], [1])


def test_cost_per_correct():
    assert stats.cost_per_correct(0.5, 25) == pytest.approx(0.02)
    assert stats.cost_per_correct(0.5, 0) is None and stats.cost_per_correct(None, 5) is None


def test_holm_adjusts_by_rank_and_keeps_the_order():
    assert stats.holm([0.02, 0.30, 0.005]) == pytest.approx([0.04, 0.30, 0.015])      # x2, x1, x3
    assert stats.holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])                    # never below the one before it
    assert stats.holm([0.03]) == [0.03] and stats.holm([]) == [] and stats.holm([0.9, 0.8]) == [1.0, 1.0]


def test_sign_flip_agrees_with_mcnemar_on_right_or_wrong_scores():
    assert stats.sign_flip([1] * 9 + [-1] + [0] * 40) == pytest.approx(stats.mcnemar(1, 9), abs=0.005)
    assert stats.sign_flip([0, 0]) == 1.0
    assert stats.sign_flip([1 / 3] * 30) < 0.001
