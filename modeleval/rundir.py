"""One folder per run, never overwritten (TAF kept logs/testrunner-<time>/ for each run):

    results/runs/2026-12-24_101503_smoke/
        settings.json    exactly what ran: suite, models, every setting after overrides
        logs/            Inspect's logs: every question, answer and score (inspect view --log-dir ...)
        summary.json     accuracy, tokens and cost per benchmark and model
"""

import json
from datetime import datetime
from pathlib import Path

from modeleval.settings import ROOT, Settings

RUNS_DIR = ROOT / "results" / "runs"
COMPARISONS_DIR = ROOT / "results" / "comparisons"      # reports that cover several runs


def create(settings: Settings, runs_dir: Path = RUNS_DIR) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    path = runs_dir / f"{stamp}_{settings.suite}"
    n = 1
    while path.exists():                       # two runs in the same second: never overwrite
        n += 1
        path = runs_dir / f"{stamp}_{settings.suite}_{n}"
    (path / "logs").mkdir(parents=True)
    write_json(path / "settings.json", settings.to_dict())
    return path


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
