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
    est_input_tokens: int = 200            # rough tokens per question, only for --dry-run estimates
    est_output_tokens: int = 300
    note: str = ""


BENCHMARKS: dict[str, Benchmark] = {
    "gsm8k": Benchmark(
        name="gsm8k",
        task="inspect_evals/gsm8k",
        params={"fewshot": 0},             # Inspect's own default is 10 worked examples; ours is zero-shot
        est_input_tokens=150,
        est_output_tokens=250,
        note="Grade-school maths word problems; the final number must match",
    ),
    "mmlu_pro": Benchmark(
        name="mmlu_pro",
        task="inspect_evals/mmlu_pro",
        params={"fewshot": 0},
        # Inspect's task shuffles with no seed by default, so runs (or models) could get different questions
        # and couldn't be paired. We turn that off; run.py does the shuffling, with sample_seed.
        fixed={"shuffle": False},
        est_input_tokens=300,
        est_output_tokens=700,
        note="University-level multiple choice in 14 subjects, up to 10 options; the letter must match",
    ),
    "selftest": Benchmark(
        name="selftest",
        task="modeleval.tasks.selftest:selftest",
        est_input_tokens=30,
        est_output_tokens=20,
        note="Five local arithmetic questions, for testing the pipeline",
    ),
}


def load_task(benchmark: Benchmark):
    """What to hand Inspect: a registry name as is, or our own task function for "module:function"."""
    if ":" in benchmark.task:
        module, function = benchmark.task.split(":", 1)
        return getattr(importlib.import_module(module), function)
    return benchmark.task
