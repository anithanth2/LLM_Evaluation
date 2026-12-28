"""Read a finished run folder: every model's score on every question, plus tokens and cost.

Scores come from Inspect's logs. Prices are the ones in the run's own settings.json, so an old
run keeps the cost it really had.
"""

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from modeleval.analysis.corrections import corrected_scores
from modeleval.benchmarks import BENCHMARKS
from modeleval.costs import split_tokens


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
    cost_usd: float | None = None                    # the tested model only
    judge: str | None = None                         # the model that graded the answers, if any
    judge_cost_usd: float | None = None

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


def score_of(sample, bench: str, where: str = "") -> float | None:
    """1 for right, 0 for wrong; None if the question was never scored."""
    from inspect_ai.scorer import value_to_float

    if sample.error or not sample.scores:
        return None
    rules = BENCHMARKS.get(bench)
    value = next(iter(sample.scores.values())).value
    if isinstance(value, float) and math.isnan(value):       # the judge gave no usable label
        return None
    if rules and rules.labels and value in rules.labels:     # a judge's label (XSTest)
        return float(rules.labels[value])
    if isinstance(value, dict) and rules and rules.score_key in value:      # several values (IFEval)
        value = value[rules.score_key]
    if value in ("C", "I") or isinstance(value, (bool, int, float)):
        number = value_to_float()(value)
        if 0 <= number <= 1:
            return number
    raise AnalysisError(f"{where}: can't read the score {value!r} as right or wrong. "
                        "This benchmark needs a score_key or labels in modeleval/benchmarks.py")


def _dollars(spec: dict, tokens: tuple[int, int]) -> float:
    return (tokens[0] * spec["input_price"] + tokens[1] * spec["output_price"]) / 1_000_000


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
            value = score_of(s, bench, f"{file.name}, question {s.id}")
            if value is None:
                r.errors += 1
                continue
            scored.append(s)
            r.scores.setdefault(s.id, []).append(value)
            r.questions[s.id] = s.input if isinstance(s.input, str) else str([m.text for m in s.input])
        tested, judging = split_tokens(log.stats)
        r.cost_usd = _dollars(spec, tested)
        judge = settings.get("judges", {}).get(bench)        # runs from before XSTest have no "judges"
        if judge:
            r.judge, r.judge_cost_usd = judge["name"], _dollars(judge, judging)
        results[key] = r
        fixed = _corrected(r, scored)
        if fixed:
            corrected[key] = fixed
    if not results:
        raise AnalysisError(f"{path}: no Inspect logs in logs/")
    order = [(b, m["name"]) for b in settings["benchmarks"] for m in settings["models"]]
    return Run(path, settings, *({k: d[k] for k in order if k in d} for d in (results, corrected)))   # baseline first
