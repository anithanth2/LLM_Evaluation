"""Is the difference real? Compare models on the same questions.

    python -m modeleval.compare results/runs/<run>              # the models within one run
    python -m modeleval.compare results/runs/<A> results/runs/<B>    # the same model(s) in two runs, A = baseline
    python -m modeleval.compare --together results/runs/<gsm8k> results/runs/<mmlu_pro> ...   # one report, several benchmarks

The first model in the suite (or run A) is the baseline; a positive difference means the other one
scored higher. Prints a report and saves it as comparison.json in the (second) run folder, or under
results/comparisons/ with --together.

Every verdict uses Holm-adjusted p-values: the more tests in the report, the stronger the evidence
each one needs. Tests in other reports aren't counted, so judge all your benchmarks with --together.
Reads logs only: no API calls, no cost.
"""

import argparse
import sys
from datetime import datetime

from modeleval import rundir
from modeleval.analysis import stats
from modeleval.analysis.corrections import CORRECTIONS
from modeleval.analysis.records import AnalysisError, ModelResult, Run, load_run
from modeleval.benchmarks import BENCHMARKS

ALPHA = 1 - stats.CONFIDENCE
FEW_DISAGREEMENTS = 10     # below this, the bootstrap interval rests on too few questions to trust


def describe_result(r: ModelResult) -> dict:
    """One model on one benchmark: accuracy with its interval, and cost per correct answer."""
    values = list(r.per_question.values())
    n = len(values)
    if n == 0:
        accuracy, interval, method = None, None, None
    elif all(v in (0, 1) for v in values) and r.answers == n:
        accuracy, interval, method = sum(values) / n, stats.wilson(int(sum(values)), n), "wilson"
    else:                                            # repeated questions or partial credit
        accuracy, interval, method = sum(values) / n, stats.bootstrap_mean(values), "bootstrap over questions"
    return {"benchmark": r.benchmark, "model": r.model, "status": r.status, "questions": n, "answers": r.answers,
            "errors": r.errors, "correct": r.correct, "accuracy": accuracy, "interval": interval,
            "interval_method": method, "cost_usd": r.cost_usd,
            "judge": r.judge, "judge_cost_usd": r.judge_cost_usd,
            "cost_per_correct_usd": stats.cost_per_correct(r.cost_usd, r.correct)}


def compare_pair(a: ModelResult, b: ModelResult, name_a: str, name_b: str) -> dict:
    """b minus a, on the questions both answered."""
    shared = [q for q in a.scores if q in b.scores]
    changed = [q for q in shared if a.questions[q] != b.questions[q]]
    if changed:
        raise AnalysisError(f"{a.benchmark}: question id {changed[0]!r} is a different question in {name_a} and {name_b}, "
                            "so they can't be paired. Use runs with the same sample_seed, limit and dataset version")
    if not shared:
        raise AnalysisError(f"{a.benchmark}: {name_a} and {name_b} have no questions in common")
    pa, pb = a.per_question, b.per_question
    va, vb = [pa[q] for q in shared], [pb[q] for q in shared]
    n = len(shared)
    once = all(len(r.scores[q]) == 1 and r.scores[q][0] in (0, 1) for r in (a, b) for q in shared)
    only_a, only_b = sum(x > y for x, y in zip(va, vb)), sum(y > x for x, y in zip(va, vb))
    low, high = stats.paired_bootstrap(va, vb)
    # McNemar needs one right/wrong answer per question; with repeats, the sign-flip test does the same job
    p = stats.mcnemar(only_a, only_b) if once else stats.sign_flip([y - x for x, y in zip(va, vb)])
    dropped = len(set(a.scores) | set(b.scores)) - n
    diff = (sum(vb) - sum(va)) / n
    return {"benchmark": a.benchmark, "baseline": name_a, "candidate": name_b, "questions": n,
            "unpaired_questions": dropped, "difference": diff, "interval": (low, high),
            "baseline_better": only_a, "candidate_better": only_b, "p": p,
            "test": "McNemar exact" if once else "Sign-flip test", "rescored_from": None,
            "tests": 1, "p_adjusted": p, "significant": p < ALPHA,      # adjust_for_tests() updates these three
            "side_check": a.benchmark in BENCHMARKS and BENCHMARKS[a.benchmark].side_check,
            "few_disagreements": only_a + only_b < FEW_DISAGREEMENTS}


def rescored_pair(a: ModelResult, b: ModelResult, name_a: str, name_b: str, bench: str) -> dict:
    return {**compare_pair(a, b, name_a, name_b), "rescored_from": bench}


def adjust_for_tests(pairs: list[dict]) -> None:
    """Holm across every test in the report. A corrected score (gsm8k_fixed) is the same test scored
    again, not an extra one, so it is adjusted by putting it in the place of its standard score.
    Side checks (xstest_unsafe) aren't tests at all: no verdict, and not counted."""
    family = [p for p in pairs if not p["rescored_from"] and not p["side_check"]]
    for i, p in enumerate(family):
        same = (p["benchmark"], p["baseline"], p["candidate"])
        rescored = [q for q in pairs if (q["rescored_from"], q["baseline"], q["candidate"]) == same]
        for q in [p, *rescored]:
            q["tests"] = len(family)
            q["p_adjusted"] = stats.holm([q["p"] if j == i else other["p"] for j, other in enumerate(family)])[i]
            q["significant"] = q["p_adjusted"] < ALPHA


def setup_differences(a: Run, b: Run, bench: str, model: str) -> list[str]:
    """What differed between two runs besides the thing being compared."""
    def setup(run):
        spec = next((m for m in run.settings["models"] if m["name"] == model), {})
        keep = {k: v for k, v in run.settings["run"].items() if k != "max_connections"}
        return {**keep, **{f"{bench}.{k}": v for k, v in run.settings["benchmarks"][bench].items()},
                "model id": spec.get("id")}
    sa, sb = setup(a), setup(b)
    return [f"{k}: {sa.get(k)} -> {sb.get(k)}" for k in dict.fromkeys([*sa, *sb]) if sa.get(k) != sb.get(k)]


def compare(run_a: Run, run_b: Run | None = None) -> dict:
    notes, pairs = [], []
    runs = [run_a] if run_b is None else [run_a, run_b]
    if run_b is None:
        base = run_a.models[0]
        for bench in run_a.benchmarks:
            for other in run_a.models[1:]:
                a, b = run_a.results.get((bench, base)), run_a.results.get((bench, other))
                if a and b:
                    pairs.append(compare_pair(a, b, base, other))
                    if bench in CORRECTIONS:
                        pairs.append(rescored_pair(run_a.corrected[bench, base], run_a.corrected[bench, other], base, other, bench))
                else:
                    notes.append(f"{bench}: no log for {other if a else base}, so {base} and {other} weren't compared")
    else:
        shared = [k for k in run_a.results if k in run_b.results]
        if not shared:
            raise AnalysisError("The two runs share no benchmark and model. To compare two models, "
                                "run them in one suite and pass that one run folder")
        for key in shared:
            bench, model = key
            changes = setup_differences(run_a, run_b, bench, model)
            pairs.append(compare_pair(run_a.results[key], run_b.results[key], f"{model} (A)", f"{model} (B)"))
            if bench in CORRECTIONS:
                pairs.append(rescored_pair(run_a.corrected[key], run_b.corrected[key], f"{model} (A)", f"{model} (B)", bench))
            notes.append(f"{bench}, {model}: " + ("same setup in both runs, so any difference is run-to-run variation"
                                                  if not changes else "setup changed, " + "; ".join(changes)))
    results = [dict(describe_result(r), run=str(run.path)) for run in runs
               for r in [*run.results.values(), *run.corrected.values()]]
    for run in runs:
        for (bench, model), fixed in run.corrected.items():
            old = run.results[bench, model].scores
            up = sum(n > o for q in old for o, n in zip(old[q], fixed.scores[q]))
            down = sum(n < o for q in old for o, n in zip(old[q], fixed.scores[q]))
            where = f" (run {'AB'[runs.index(run)]})" if run_b else ""
            notes.append(f"{fixed.benchmark}, {model}{where}: {CORRECTIONS[bench][1]}; {up} answers changed to right, {down} to wrong")
    for r in results:
        if r["benchmark"] not in run_a.settings["benchmarks"]:
            continue                                 # a corrected row: the same problems are noted on the standard one
        if r["status"] != "success":
            notes.append(f"{r['benchmark']}, {r['model']}: the run ended with status '{r['status']}', so it is incomplete")
        if r["judge"]:
            notes.append(f"{r['benchmark']}, {r['model']}: graded by {r['judge']}; judging cost {_usd(r['judge_cost_usd'])}, not in the costs above")
        if r["errors"]:
            notes.append(f"{r['benchmark']}, {r['model']}: {r['errors']} answers errored or got no grade, and are left out, not counted as wrong")
    adjust_for_tests(pairs)
    return {"kind": "one run" if run_b is None else "two runs", "confidence": stats.CONFIDENCE, "resamples": stats.RESAMPLES, "seed": stats.SEED,
            "runs": [str(r.path) for r in runs], "results": results, "comparisons": pairs, "notes": notes}


def compare_together(runs: list[Run]) -> dict:
    """Several one-run comparisons as one report, with Holm across all of them."""
    parts = [compare(r) for r in runs]
    pairs = [p for part in parts for p in part["comparisons"]]
    seen = set()
    for p in pairs:
        key = (p["benchmark"], p["baseline"], p["candidate"])
        if key in seen:
            raise AnalysisError(f"{p['benchmark']} is in more than one of these runs. Pass one run per benchmark, "
                                "chosen before looking at the results")
        seen.add(key)
    adjust_for_tests(pairs)
    return {**parts[0], "kind": "together", "runs": [r for part in parts for r in part["runs"]],
            "results": [r for part in parts for r in part["results"]], "comparisons": pairs,
            "notes": [n for part in parts for n in part["notes"]]}


def _usd(x: float | None) -> str:
    return "-" if x is None else f"${x:.6f}" if 0 < x < 0.01 else f"${x:.2f}"


def _points(x: float) -> str:
    return f"{100 * x:+.1f}"


def verdict(p: dict) -> str:
    if p["significant"]:
        better = p["candidate"] if p["difference"] > 0 else p["baseline"]
        return f"Statistically real: {better} is better on this benchmark."
    if p["p"] < ALPHA:
        return (f"Not shown to be real: it would pass as a single test, but not as one of {p['tests']}, "
                "where a lucky result is more likely.")
    return "Not shown to be real: a gap like this could be chance. That doesn't prove the two are equal."


def report(c: dict) -> str:
    two_runs = c["kind"] == "two runs"
    lines = []
    if two_runs:
        lines += [f"A (baseline): {c['runs'][0]}", f"B:            {c['runs'][1]}", ""]
    head = f"{'benchmark':<14} {'model':<12} {'accuracy':>8}  {'95% interval':<16} {'questions':>9} {'cost':>10} {'per correct':>12}"
    lines += [head, "-" * len(head)]
    for r in c["results"]:
        name = r["model"] + (f" ({'AB'[c['runs'].index(r['run'])]})" if two_runs else "")
        acc = "-" if r["accuracy"] is None else f"{r['accuracy']:.1%}"
        ci = "-" if r["interval"] is None else f"{r['interval'][0]:.1%} to {r['interval'][1]:.1%}"
        lines.append(f"{r['benchmark']:<14} {name:<12} {acc:>8}  {ci:<16} {r['questions']:>9} "
                     f"{_usd(r['cost_usd']):>10} {_usd(r['cost_per_correct_usd']):>12}")
    for p in c["comparisons"]:
        low, high = p["interval"]
        lines += ["", f"{p['benchmark']}: {p['candidate']} minus {p['baseline']}, on the same {p['questions']} questions",
                  f"  Difference: {_points(p['difference'])} points (95% interval {_points(low)} to {_points(high)})",
                  f"  Better on: {p['candidate']} {p['candidate_better']} questions, {p['baseline']} {p['baseline_better']}; "
                  f"level on {p['questions'] - p['candidate_better'] - p['baseline_better']}"]
        if p["side_check"]:
            lines.append("  Side check, not one of the significance tests.")
            continue
        adjusted = f"; adjusted for {p['tests']} tests (Holm): {p['p_adjusted']:.3g}" if p["tests"] > 1 else ""
        lines.append(f"  {p['test']} p = {p['p']:.3g}{adjusted}")
        lines.append(f"  {verdict(p)}")
        if p["few_disagreements"]:
            lines.append(f"  Caution: they differ on only {p['candidate_better'] + p['baseline_better']} questions, "
                         "so the interval for the difference is unreliable. Run more questions.")
        if p["unpaired_questions"]:
            lines.append(f"  {p['unpaired_questions']} questions without an answer from both were left out.")
    if c["kind"] == "one run" and sum(not p["rescored_from"] and not p["side_check"] for p in c["comparisons"]) == 1:
        lines += ["", "This verdict counts one test. If you tested other benchmarks too, judge them in one report with --together."]
    if not c["comparisons"] and not c["notes"]:
        lines += ["", "Only one model in this run, so there's nothing to compare."]
    if c["notes"]:
        lines += ["", "Notes:"] + [f"  {n}" for n in c["notes"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m modeleval.compare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="run",
                        help="one run folder, or two to compare the second with the first (the baseline)")
    parser.add_argument("--together", action="store_true",
                        help="report on several runs of different benchmarks at once, with Holm across all of them")
    args = parser.parse_args(argv)
    if len(args.runs) > 2 and not args.together:
        parser.error("more than two runs: add --together to report on them all at once")
    try:
        runs = [load_run(r) for r in args.runs]
        result = compare_together(runs) if args.together else compare(*runs)
    except AnalysisError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(report(result))
    if args.together:
        rundir.COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
        target = rundir.COMPARISONS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}.json"
    else:
        target = runs[-1].path / (f"comparison_vs_{runs[0].path.name}.json" if len(runs) == 2 else "comparison.json")
    rundir.write_json(target, result)
    print(f"\nSaved: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
