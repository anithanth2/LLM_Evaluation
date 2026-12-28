"""The statistics behind a comparison. Plain functions on plain numbers: no Inspect, no files.

    wilson(correct, n)            interval for one model's accuracy (each question asked once)
    bootstrap_mean(values)        interval for a mean; used for accuracy when epochs > 1
    paired_bootstrap(a, b)        interval for the accuracy difference on the same questions
    mcnemar(only_a, only_b)       exact p-value from the questions the two disagree on
    sign_flip(differences)        the same idea when questions were repeated (epochs > 1)
    holm(p_values)                p-values adjusted for running several tests
    cost_per_correct(cost, n)     dollars per correct answer

The question is always the unit. Asking 50 questions 3 times is 50 observations, not 150:
repeats of a question are averaged first, otherwise the intervals would be too narrow.
"""

import math
from statistics import NormalDist

import numpy as np

CONFIDENCE = 0.95
RESAMPLES = 10_000
SEED = 42                  # fixed, so the same logs always give the same report


def wilson(correct: int, n: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """Wilson score interval. Unlike p ± 1.96·SE it stays inside 0-100% and still has a width at 100%,
    which matters on GSM8K, where scores are close to the ceiling."""
    if n < 1 or not 0 <= correct <= n:
        raise ValueError(f"need 0 <= correct <= n and n >= 1, got correct={correct}, n={n}")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low = 0.0 if correct == 0 else centre - half
    high = 1.0 if correct == n else centre + half
    return low, high


def bootstrap_mean(values, confidence: float = CONFIDENCE, resamples: int = RESAMPLES,
                   seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of one value per question.

    Resampling n questions with replacement only depends on how often each distinct value is drawn,
    so drawing those counts (a multinomial) is the same thing and fast for any benchmark size."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 1:
        raise ValueError("need at least one question")
    distinct, counts = np.unique(values, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(n, counts / n, size=resamples)
    means = draws @ distinct / n
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_bootstrap(a, b, **kwargs) -> tuple[float, float]:
    """Interval for mean(b) - mean(a), where a[i] and b[i] are scores on the same question i.
    Resampling whole questions keeps the pairing, so shared easy and hard questions cancel out."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired scores must line up: {len(a)} vs {len(b)}")
    return bootstrap_mean(b - a, **kwargs)


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test. If the models were equally good, a question that only one of
    them gets right would be a coin flip; this is the chance of a split at least this uneven."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1))      # whole numbers, so exact for any n
    return min(1.0, 2 * tail / 2**n)


def sign_flip(differences, resamples: int = RESAMPLES, seed: int = SEED) -> float:
    """McNemar's coin flip for averaged scores. If the models were equally good, each question's
    difference could as easily have had the opposite sign; this is how often random signs give a
    total at least as large. With one right/wrong answer per question it is McNemar's test, simulated."""
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]                                          # ties say nothing about which is better
    if len(d) == 0:
        return 1.0
    signs = np.random.default_rng(seed).integers(0, 2, size=(resamples, len(d)), dtype=np.int8) * 2 - 1
    as_large = np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9)
    return float((as_large + 1) / (resamples + 1))         # + 1: a simulated p-value is never exactly 0


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the same order: compare each with 0.05 as usual.
    The smallest is multiplied by the number of tests, the next by one fewer, and so on; none may be
    smaller than the one before it, so once one fails, all larger ones fail too."""
    adjusted = [0.0] * len(p_values)
    so_far = 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        so_far = max(so_far, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = so_far
    return adjusted


def cost_per_correct(cost_usd: float | None, correct: float) -> float | None:
    """None when the cost is unknown or nothing was correct (no such price exists)."""
    if cost_usd is None or correct <= 0:
        return None
    return cost_usd / correct
