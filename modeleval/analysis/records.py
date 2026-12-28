"""Read a finished run folder: every model's score on every question, plus tokens and cost.

Scores come from Inspect's logs. Prices are the ones in the run's own settings.json, so an old
run keeps the cost it really had.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from modeleval.analysis.corrections import corrected_scores
from modeleval.benchmarks import BENCHMARKS


class AnalysisError(ValueError):
    """A run folder that can't be analysed or compared: the message says why."""


@dataclass
class ModelResult:
    """One model on one benchmark."""
    benchmark: str
    model: str
    scores: dict = field(default_factory=dict)       # question id -> [score per epoch], errors left out
    questions: dict = field(default_factory=dict)    # question id -> question text, to check that pairs match
    errors: int = 0                                  # answers with no score (API errors after all retries)
    status: str = "success"
    cost_usd: float | None = None

    @property
    def per_question(self) -> dict:
        """question id -> mean score over epochs"""
        return {q: sum(s) / len(s) for q, s in self.scores.items()}

    @property
    def answers(self) -> int:
        return sum(len(s) for s in self.scores.values())

    @property
    def correct(self) -> float:
        return sum(sum(s) for s in self.scores.values())


@dataclass
class Run:
    path: Path
    settings: dict
    results: dict                                    # (benchmark, model) -> ModelResult, Inspect's own scores
    corrected: dict = field(default_factory=dict)    # the same, rescored; only benchmarks in corrections.py

    @property
    def models(self) -> list[str]:
        """In the suite's order: the first one is the baseline."""
        return [m["name"] for m in self.settings["models"]]

    @property
    def benchmarks(self) -> list[str]:
        return list(self.settings["benchmarks"])


def _score(sample, where: str, score_key: str | None = None) -> float | None:
    """1 for right, 0 for wrong; None if the question was never scored.
    score_key: which value to use when the score holds several (IFEval)."""
    from inspect_ai.scorer import value_to_float

    if sample.error or not sample.scores:
        return None
    value = next(iter(sample.scores.values())).value
    if isinstance(value, dict) and score_key in value:
        value = value[score_key]
    if value in ("C", "I") or isinstance(value, (bool, int, float)):
        number = value_to_float()(value)
        if 0 <= number <= 1:
            return number
    raise AnalysisError(f"{where}: can't read the score {value!r} as right or wrong. "
                        "This benchmark needs a score_key in modeleval/benchmarks.py")


def _corrected(r: ModelResult, samples: list) -> ModelResult | None:
    """The same answers, scored with the benchmark's correction. None if it has none."""
    scores = corrected_scores(r.benchmark, [(s.output.completion, s.target) for s in samples])
    if scores is None:
        return None
    fixed = replace(r, benchmark=f"{r.benchmark}_fixed", scores={})
    for s, right in zip(samples, scores):
        fixed.scores.setdefault(s.id, []).append(float(right))
    return fixed


def load_run(path) -> Run:
    from inspect_ai.log import read_eval_log

    path = Path(path)
    if not (path / "settings.json").exists():
        raise AnalysisError(f"{path} isn't a run folder (no settings.json). Runs are under results/runs/")
    settings = json.loads((path / "settings.json").read_text(encoding="utf-8"))
    specs = {m["id"]: m for m in settings["models"]}

    results, corrected = {}, {}
    for file in sorted((path / "logs").glob("*.eval")):
        log = read_eval_log(str(file))
        spec = specs.get(log.eval.model)
        if spec is None:
            raise AnalysisError(f"{file.name}: model {log.eval.model} isn't in this run's settings.json")
        bench = (log.eval.metadata or {}).get("benchmark", log.eval.task)
        key = (bench, spec["name"])
        if key in results:
            raise AnalysisError(f"{path}: more than one log for {bench} on {spec['name']}")
        r = ModelResult(bench, spec["name"], status=log.status)
        scored = []
        for s in log.samples or []:
            value = _score(s, f"{file.name}, question {s.id}", BENCHMARKS[bench].score_key if bench in BENCHMARKS else None)
            if value is None:
                r.errors += 1
                continue
            scored.append(s)
            r.scores.setdefault(s.id, []).append(value)
            r.questions[s.id] = s.input if isinstance(s.input, str) else str([m.text for m in s.input])
        usage = (log.stats.model_usage or {}).values() if log.stats else []
        tokens_in = sum((u.input_tokens or 0) + (u.input_tokens_cache_write or 0) + (u.input_tokens_cache_read or 0)
                        for u in usage)
        tokens_out = sum(u.output_tokens or 0 for u in usage)
        r.cost_usd = (tokens_in * spec["input_price"] + tokens_out * spec["output_price"]) / 1_000_000
        results[key] = r
        fixed = _corrected(r, scored)
        if fixed:
            corrected[key] = fixed
    if not results:
        raise AnalysisError(f"{path}: no Inspect logs in logs/")
    order = [(b, m["name"]) for b in settings["benchmarks"] for m in settings["models"]]
    return Run(path, settings, *({k: d[k] for k in order if k in d} for d in (results, corrected)))   # baseline first
