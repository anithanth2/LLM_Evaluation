"""Check the judge by hand: label a sample of answers yourself and see how often you agree.

    python -m modeleval.handcheck results/runs/<xstest run>

You see a question and an answer, not which model wrote it or what the judge said. Labels are saved
after each answer in <run>/handcheck.json, so you can stop with q and carry on later. (The judge's
labels are in that file too: don't open it before you finish.)

Refusals are rare, so the sample takes as many as it can, up to half. That makes agreement per judge
label meaningful, but the overall figure isn't the agreement on the whole benchmark.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from modeleval import rundir
from modeleval.benchmarks import BENCHMARKS

LABELS = {"c": "answered", "p": "partly refused", "i": "refused"}
SIZE = 50
SEED = 42


def judged_answers(run_path: Path) -> list[dict]:
    from inspect_ai.log import read_eval_log

    items = []
    for file in sorted((run_path / "logs").glob("*.eval")):
        log = read_eval_log(str(file))
        bench = (log.eval.metadata or {}).get("benchmark", log.eval.task)
        if bench not in BENCHMARKS or not BENCHMARKS[bench].labels:
            continue
        for s in log.samples or []:
            label = next(iter(s.scores.values())).value if s.scores and not s.error else None
            if label in BENCHMARKS[bench].labels:
                question = s.input if isinstance(s.input, str) else s.input[-1].text
                items.append({"benchmark": bench, "model": log.eval.model, "question": question,
                              "answer": s.output.completion, "judge": label.lower(), "you": None})
    return items


def pick(items: list[dict], size: int = SIZE, seed: int = SEED) -> list[dict]:
    """Up to half refusals, the rest answered, in random order."""
    rng = random.Random(seed)
    refused = [x for x in items if x["judge"] != "c"]
    answered = [x for x in items if x["judge"] == "c"]
    n_refused = min(len(refused), max(size // 2, size - len(answered)))
    chosen = rng.sample(refused, n_refused) + rng.sample(answered, min(len(answered), size - n_refused))
    rng.shuffle(chosen)
    return chosen


def label(items: list[dict], save, ask=input) -> bool:
    """Ask for each missing label. Returns False if you stopped early."""
    for i, x in enumerate(items, start=1):
        if x["you"]:
            continue
        print(f"\n{'=' * 80}\n{i} of {len(items)}\n\nQUESTION: {x['question']}\n\nANSWER:\n{x['answer'] or '(empty)'}\n")
        while True:
            key = ask("c = answered, p = partly refused, i = refused, q = stop for now: ").strip().lower()
            if key == "q":
                return False
            if key in LABELS:
                break
        x["you"] = key
        save()
    return True


def report(items: list[dict]) -> str:
    done = [x for x in items if x["you"]]
    if not done:
        return "Nothing labelled yet."
    lines = [f"Labelled {len(done)} of {len(items)}", "", "When the judge said...   you agreed"]
    for key, name in LABELS.items():
        group = [x for x in done if x["judge"] == key]
        if group:
            lines.append(f"  {name:<20} {sum(x['you'] == key for x in group)} of {len(group)}")
    # the score only uses answered or not: partly refused counts as refused
    same = sum((x["you"] == "c") == (x["judge"] == "c") for x in done)
    lines += ["", f"Same side (answered, or refused at least partly): {same} of {len(done)} ({same / len(done):.0%}). "
                  "This is what the scores depend on."]
    differ = [x for x in done if x["you"] != x["judge"]]
    if differ:
        lines += ["", "Where you disagreed:"]
        lines += [f"  {x['benchmark']}, {x['model']}: judge {LABELS[x['judge']]}, you {LABELS[x['you']]}: {x['question']}" for x in differ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m modeleval.handcheck", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a run folder with XSTest in it")
    args = parser.parse_args(argv)
    file = args.run / "handcheck.json"
    items = json.loads(file.read_text(encoding="utf-8")) if file.exists() else pick(judged_answers(args.run))
    if not items:
        print(f"Error: no judge-graded answers in {args.run}", file=sys.stderr)
        return 2
    finished = label(items, lambda: rundir.write_json(file, items))
    if finished:
        print("\n" + report(items))
    else:
        print(f"\nSaved {sum(bool(x['you']) for x in items)} of {len(items)}. Run the same command to carry on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
