"""Run a suite of benchmarks on the suite's models, with Inspect.

    python -m modeleval.run suites/smoke.yaml --dry-run       # what would run, and the estimated cost
    python -m modeleval.run suites/smoke.yaml                 # run it
    python -m modeleval.run suites/smoke.yaml -p limit=10 -p models=haiku   # override for this run

Each run gets its own folder under results/runs/ with settings.json, Inspect's logs and summary.json.
Browse every question and answer with:  inspect view --log-dir results/runs/<run folder>/logs

Errors (timeouts, API failures) are retried; wrong answers are results and are never retried.
"""

import argparse
import os
import sys

from dotenv import load_dotenv

from modeleval import costs, rundir
from modeleval import scripted_model  # noqa: F401  registers the free "scripted" stand-in model with Inspect
from modeleval.analysis.records import score_of
from modeleval.benchmarks import BENCHMARKS, load_task, prepare
from modeleval.settings import ROOT, Settings, SettingsError, resolve

RETRY_ON_ERROR = 2        # retries for a question that errored (API error, timeout); wrong answers aren't errors
MAX_ERROR_SHARE = 0.1     # a benchmark run stops if more than 10% of its questions error


def describe(settings: Settings) -> str:
    """The resolved settings, printed before anything runs (TAF printed its 'Global Test input params')."""
    run = settings.run
    lines = [f"Suite: {settings.suite}" + (f" ({settings.description})" if settings.description else ""),
             f"Models: " + ", ".join(f"{m.name} ({m.id})" for m in settings.models),
             "Settings: " + "  ".join(f"{k}={v}" for k, v in run.items())]
    if settings.overrides:
        lines.append("Overrides from the command line: " + "  ".join(settings.overrides))
    for name, params in settings.benchmarks.items():
        shown = "  ".join(f"{k}={v}" for k, v in params.items()) or "(no parameters)"
        lines.append(f"  {name:<14} {shown}   [{BENCHMARKS[name].task}]")
    return "\n".join(lines)


def dry_run_text(settings: Settings) -> str:
    rows = costs.estimate(settings)
    lines = []
    for r in rows:
        n = "all" if r["questions"] is None else r["questions"]
        epochs = f" × {r['epochs']} epochs" if r["epochs"] > 1 else ""
        lines.append(f"  {r['benchmark']:<14} {r['model']:<8} {n} questions{epochs}   ~{costs.format_usd(r['estimated_usd'])}")
    known = [r["estimated_usd"] for r in rows if r["estimated_usd"] is not None]
    total = costs.format_usd(sum(known)) if len(known) == len(rows) else costs.format_usd(None)
    lines.append(f"Estimated cost: {total} (rough: average tokens per question × prices in configs/models.yaml)")
    return "\n".join(lines)


def check_keys(settings: Settings) -> None:
    if any(m.needs_api_key for m in [*settings.models, *settings.judges.values()]) and not os.getenv("ANTHROPIC_API_KEY"):
        raise SettingsError("ANTHROPIC_API_KEY isn't set. Put it in .env (see .env.example), "
                            "or use -p models=mock for a free pipeline check.")


def summarize(logs, settings: Settings) -> list[dict]:
    """One row per benchmark × model from Inspect's logs: accuracy, questions, errors, tokens, cost."""
    by_id = {m.id: m for m in settings.models}
    rows = []
    for log in logs:
        model = by_id.get(log.eval.model)
        bench = (log.eval.metadata or {}).get("benchmark", log.eval.task)   # set when the run started
        score = log.results.scores[0] if log.results and log.results.scores else None
        metric = BENCHMARKS[bench].metric if bench in BENCHMARKS else "accuracy"
        accuracy = score.metrics[metric].value if score and metric in score.metrics else None
        samples = log.samples or []
        if bench in BENCHMARKS and BENCHMARKS[bench].labels:      # graded by a judge: count the labels ourselves
            scores = [x for x in (score_of(s, bench) for s in samples) if x is not None]
            accuracy = sum(scores) / len(scores) if scores else None
        (tokens_in, tokens_out), judge_tokens = costs.split_tokens(log.stats)
        judge = settings.judges.get(bench)
        rows.append({
            "benchmark": bench,
            "model": model.name if model else log.eval.model,
            "status": log.status,
            "accuracy": accuracy,
            "questions": log.results.total_samples if log.results else len(samples),
            "scored": log.results.completed_samples if log.results else None,
            "errors": sum(1 for s in samples if s.error),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "cost_usd": costs.dollars(model, tokens_in, tokens_out) if model else None,
            "judge": judge.name if judge else None,
            "judge_cost_usd": costs.dollars(judge, *judge_tokens) if judge else None,
            "log_file": log.location,
        })
    return rows


def summary_table(rows: list[dict]) -> str:
    head = f"{'benchmark':<14} {'model':<8} {'accuracy':>9} {'scored':>7} {'errors':>7} {'tokens in/out':>16} {'cost':>9}"
    lines = [head, "-" * len(head)]
    for r in rows:
        acc = "-" if r["accuracy"] is None else f"{r['accuracy']:.1%}"
        lines.append(f"{r['benchmark']:<14} {r['model']:<8} {acc:>9} {str(r['scored']):>7} {r['errors']:>7} "
                     f"{r['input_tokens']:>7,}/{r['output_tokens']:<8,} {costs.format_usd(r['cost_usd']):>9}")
    judging = sum(r["judge_cost_usd"] or 0 for r in rows)
    if judging:
        lines.append(f"Judging: {costs.format_usd(judging)}")
    total = sum(r["cost_usd"] or 0 for r in rows) + judging
    lines.append(f"Total cost: {costs.format_usd(total)}")
    return "\n".join(lines)


def run(settings: Settings, display: str | None = None, runs_dir=None):
    """Run every benchmark in the suite on every model. Returns (run folder, summary rows)."""
    from inspect_ai import eval as inspect_eval

    for name in settings.benchmarks:
        prepare(BENCHMARKS[name])                  # stops here, before any paid call, if something is missing
    path = rundir.create(settings, runs_dir) if runs_dir else rundir.create(settings)
    print(f"Run folder: {path}")
    logs = []
    for name, params in settings.benchmarks.items():
        judge, bench = settings.judges.get(name), BENCHMARKS[name]
        extra = {"model_roles": {costs.JUDGE_ROLE: judge.id}} if judge else {}
        if bench.max_tokens:
            extra["max_tokens"] = bench.max_tokens
        logs += inspect_eval(
            load_task(bench),
            task_args={k: v for k, v in params.items() if k != "judge"},
            metadata={"benchmark": name, "suite": settings.suite},
            model=[m.id for m in settings.models],
            limit=settings.run["limit"],
            sample_shuffle=settings.run["sample_seed"],
            epochs=settings.run["epochs"],
            max_connections=settings.run["max_connections"],
            retry_on_error=RETRY_ON_ERROR,
            fail_on_error=MAX_ERROR_SHARE,
            log_dir=str(path / "logs"),
            display=display,
            **extra,
        )
    rows = summarize(logs, settings)
    rundir.write_json(path / "summary.json", {"settings": settings.to_dict(), "results": rows})
    return path, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m modeleval.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", help="suite file, e.g. suites/smoke.yaml")
    parser.add_argument("-p", "--param", action="append", default=[], metavar="KEY=VALUE",
                        help="override a setting for this run: limit=10, models=haiku, gsm8k.fewshot=5")
    parser.add_argument("--dry-run", action="store_true", help="show what would run and the estimated cost; run nothing")
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    try:
        settings = resolve(args.suite, args.param)
        print(describe(settings))
        print("Estimate:")
        print(dry_run_text(settings))
        if args.dry_run:
            print("Nothing was run (--dry-run).")
            return 0
        check_keys(settings)
        path, rows = run(settings)
    except SettingsError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    print("\n" + summary_table(rows))
    print(f"\nSaved: {path / 'summary.json'}\nBrowse every answer: inspect view --log-dir {path / 'logs'}")
    print(f"Intervals and comparison: python -m modeleval.compare {path}")
    return 0 if all(r["status"] == "success" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
