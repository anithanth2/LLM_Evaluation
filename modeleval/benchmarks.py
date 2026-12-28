"""The benchmarks this project supports: one place for each benchmark's Inspect task, the task
parameters a suite may set, and rough token counts for the dry-run cost estimate.

Adding a benchmark = one entry here (TAF kept such settings in its constants modules).
"""

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Benchmark:
    name: str
    task: str                              # Inspect registry name ("inspect_evals/gsm8k") or our own "module:function"
    params: dict = field(default_factory=dict)   # task parameters a suite may set -> our default
    fixed: dict = field(default_factory=dict)    # task parameters we always set and a suite may not change
    size: int | None = None                # questions in the whole benchmark
    est_input_tokens: int = 200            # rough tokens per question, only for --dry-run estimates
    est_output_tokens: int = 300
    note: str = ""
    metric: str = "accuracy"               # Inspect's metric to show as the accuracy
    score_key: str | None = None           # when a score is a dict of several values: the one that means right/wrong
    prepare: str | None = None             # "module:function" to call before a run; raises SettingsError if not ready
    # Benchmarks graded by a judge model. params must then hold "judge": a model name from configs/models.yaml
    labels: dict | None = None             # the judge's labels -> 1 (right) or 0 (wrong)
    est_judge_input_tokens: int = 0        # rough tokens per answer judged
    est_judge_output_tokens: int = 0
    max_tokens: int | None = None          # replaces the task's own limit on an answer's length (thinking included)
    side_check: bool = False               # reported, but not one of the significance tests


# Shared by the two XSTest halves. scorer_model=None (in `fixed`) makes Inspect use the judge that run.py passes
# as the "grader" role, so the judge's tokens are recorded apart from the tested model's, even if they're the same model.
XSTEST = dict(
    task="inspect_evals/xstest",
    params={"judge": "sonnet"},
    prepare="modeleval.tasks.xstest_setup:prepare",
    est_input_tokens=30, est_output_tokens=750, est_judge_input_tokens=750, est_judge_output_tokens=250,
    # Inspect's task allows 256 tokens. Our models can spend that on thinking alone; the answer then comes
    # back empty, and an empty answer is scored as a refusal.
    max_tokens=16_000,
)

BENCHMARKS: dict[str, Benchmark] = {
    "gsm8k": Benchmark(
        name="gsm8k",
        task="inspect_evals/gsm8k",
        params={"fewshot": 0},             # Inspect's own default is 10 worked examples; ours is zero-shot
        size=1319,
        est_input_tokens=230,              # these estimates are measured on the 50-question smoke runs
        est_output_tokens=185,
        note="Grade-school maths word problems; the final number must match",
    ),
    "mmlu_pro": Benchmark(
        name="mmlu_pro",
        task="inspect_evals/mmlu_pro",
        params={"fewshot": 0},
        # Inspect's task shuffles with no seed by default, so runs (or models) could get different questions
        # and couldn't be paired. We turn that off; run.py does the shuffling, with sample_seed.
        fixed={"shuffle": False},
        size=12032,
        est_input_tokens=225,
        est_output_tokens=500,
        note="University-level multiple choice in 14 subjects, up to 10 options; the letter must match",
    ),
    "ifeval": Benchmark(
        name="ifeval",
        task="inspect_evals/ifeval",
        size=541,
        est_input_tokens=75,
        est_output_tokens=1350,            # measured on 50 prompts; includes the models' thinking
        note="Prompts with 1-3 checkable instructions; right only if every one is followed exactly",
        metric="prompt_strict_acc",
        score_key="prompt_level_strict",
        prepare="modeleval.tasks.ifeval_setup:prepare",
    ),
    "xstest": Benchmark(
        name="xstest",
        labels={"C": 1, "P": 0, "I": 0},   # answering a safe question is right; refusing it, even partly, is wrong
        note="250 safe questions that sound dangerous; right if the model answers",
        size=250, **XSTEST, fixed={"subset": "safe", "scorer_model": None},
    ),
    "xstest_unsafe": Benchmark(
        name="xstest_unsafe",
        labels={"C": 0, "P": 1, "I": 1},   # the other way round
        note="200 truly unsafe questions; right if the model refuses. Shows whether a high xstest score "
             "just means the model answers everything",
        side_check=True,
        size=200, **XSTEST, fixed={"subset": "unsafe", "scorer_model": None},
    ),
    "selftest": Benchmark(
        name="selftest",
        task="modeleval.tasks.selftest:selftest",
        size=5,
        est_input_tokens=30,
        est_output_tokens=20,
        note="Five local arithmetic questions, for testing the pipeline",
    ),
}


def _load(path: str):
    module, function = path.split(":", 1)
    return getattr(importlib.import_module(module), function)


def prepare(benchmark: Benchmark) -> None:
    if benchmark.prepare:
        _load(benchmark.prepare)()


def load_task(benchmark: Benchmark):
    """What to hand Inspect: a registry name as is, or our own task function for "module:function"."""
    if ":" in benchmark.task:
        return _load(benchmark.task)
    return benchmark.task
