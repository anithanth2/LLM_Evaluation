"""Cost: a rough estimate before a run (--dry-run) and the real cost after it, from token counts.

Prices come from configs/models.yaml (dollars per million tokens). The estimate uses each
benchmark's rough tokens per question (modeleval/benchmarks.py); the real cost uses the token
counts Inspect records for every call.
"""

from modeleval.benchmarks import BENCHMARKS
from modeleval.settings import ModelSpec, Settings


def dollars(model: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * model.input_price + output_tokens * model.output_price) / 1_000_000


def estimate(settings: Settings, questions_per_benchmark: dict[str, int] | None = None) -> list[dict]:
    """One row per benchmark × model: questions and estimated dollars.
    questions_per_benchmark: actual counts when known; otherwise `limit` (or None: unknown)."""
    rows = []
    for name in settings.benchmarks:
        b = BENCHMARKS[name]
        n = (questions_per_benchmark or {}).get(name, settings.run["limit"])
        for m in settings.models:
            calls = None if n is None else n * settings.run["epochs"]
            cost = None if calls is None else dollars(m, calls * b.est_input_tokens, calls * b.est_output_tokens)
            rows.append({"benchmark": name, "model": m.name, "questions": n, "epochs": settings.run["epochs"],
                         "estimated_usd": cost})
    return rows


def format_usd(x: float | None) -> str:
    if x is None:
        return "unknown (no limit set: the whole benchmark)"
    return f"${x:.4f}" if x < 0.01 else f"${x:.2f}"
