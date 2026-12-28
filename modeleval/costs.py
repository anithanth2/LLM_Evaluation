"""Cost: a rough estimate before a run (--dry-run) and the real cost after it, from token counts.

Prices come from configs/models.yaml (dollars per million tokens). The estimate uses each
benchmark's rough tokens per question (modeleval/benchmarks.py); the real cost uses the token
counts Inspect records for every call.
"""

from modeleval.benchmarks import BENCHMARKS
from modeleval.settings import ModelSpec, Settings


JUDGE_ROLE = "grader"      # Inspect's name for the model that grades answers


def dollars(model: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * model.input_price + output_tokens * model.output_price) / 1_000_000


def split_tokens(stats) -> tuple[tuple[int, int], tuple[int, int]]:
    """(input, output) tokens of the tested model and of the judge, from an Inspect log's stats.
    Inspect counts the judge in the totals too, so it is taken out of them."""
    def count(usages):
        usages = list(usages)
        return (sum((u.input_tokens or 0) + (u.input_tokens_cache_write or 0) + (u.input_tokens_cache_read or 0) for u in usages),
                sum(u.output_tokens or 0 for u in usages))
    if not stats:
        return (0, 0), (0, 0)
    total = count((stats.model_usage or {}).values())
    judge = count(u for role, u in (stats.role_usage or {}).items() if role == JUDGE_ROLE)
    return (total[0] - judge[0], total[1] - judge[1]), judge


def estimate(settings: Settings, questions_per_benchmark: dict[str, int] | None = None) -> list[dict]:
    """One row per benchmark × model: questions and estimated dollars, the judge included.
    questions_per_benchmark: actual counts when known; otherwise `limit`, or the whole benchmark."""
    rows = []
    for name in settings.benchmarks:
        b = BENCHMARKS[name]
        limit = (questions_per_benchmark or {}).get(name, settings.run["limit"])
        n = b.size if limit is None else limit if b.size is None else min(limit, b.size)
        for m in settings.models:
            calls = None if n is None else n * settings.run["epochs"]
            cost = None if calls is None else dollars(m, calls * b.est_input_tokens, calls * b.est_output_tokens)
            judge = settings.judges.get(name)
            if judge and cost is not None:
                cost += dollars(judge, calls * b.est_judge_input_tokens, calls * b.est_judge_output_tokens)
            rows.append({"benchmark": name, "model": m.name, "questions": n, "epochs": settings.run["epochs"],
                         "estimated_usd": cost})
    return rows


def format_usd(x: float | None) -> str:
    if x is None:
        return "unknown (no limit set: the whole benchmark)"
    return f"${x:.4f}" if x < 0.01 else f"${x:.2f}"
