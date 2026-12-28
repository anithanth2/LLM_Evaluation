"""Resolve what a run will do: models file + suite file + command-line overrides, validated.

Precedence (highest first), as in TAF's test input:
    command line (-p key=value)  >  the suite file  >  built-in defaults

    settings = resolve("suites/smoke.yaml", overrides=["limit=10", "gsm8k.fewshot=5"])

Overrides:
    limit=10                 a run setting (see RUN_DEFAULTS)
    models=haiku,sonnet      which models (names from configs/models.yaml)
    gsm8k.fewshot=5          a benchmark parameter: <benchmark>.<parameter>

An unknown or misspelled key is an error (with a suggestion), never silently ignored.
"""

import difflib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from modeleval.benchmarks import BENCHMARKS

ROOT = Path(__file__).resolve().parent.parent
MODELS_FILE = ROOT / "configs" / "models.yaml"

# Run settings a suite's `defaults:` block or -p may set, with built-in defaults and types.
RUN_DEFAULTS = {
    "limit": None,             # questions per benchmark (None = the whole benchmark)
    "sample_seed": 42,         # shuffles the questions with this seed before taking `limit`: same questions for every model
    "epochs": 1,               # times each question is asked (for measuring run-to-run variation)
    "max_connections": 10,     # parallel API calls per model
}
RUN_TYPES = {"limit": (int, type(None)), "sample_seed": (int,), "epochs": (int,), "max_connections": (int,)}
SUITE_KEYS = {"name", "description", "models", "defaults", "benchmarks"}


class SettingsError(ValueError):
    """A problem in the models file, the suite file or an override: the message says what to fix."""


@dataclass(frozen=True)
class ModelSpec:
    name: str                  # short name used in suites, e.g. "haiku"
    id: str                    # Inspect model id, e.g. "anthropic/claude-haiku-5-5"
    input_price: float         # dollars per million input tokens
    output_price: float        # dollars per million output tokens

    @property
    def needs_api_key(self) -> bool:
        return not self.id.startswith(("scripted/", "mockllm/"))


@dataclass(frozen=True)
class Settings:
    suite: str
    description: str
    models: list[ModelSpec]
    run: dict                  # limit, sample_seed, epochs, max_connections
    benchmarks: dict           # benchmark name -> its task parameters
    suite_file: str = ""
    overrides: list = field(default_factory=list)
    judges: dict = field(default_factory=dict)   # benchmark name -> ModelSpec of its judge, where it has one

    def to_dict(self) -> dict:
        """What gets printed at the start of a run and saved as settings.json."""
        return asdict(self)


def _suggest(word: str, choices) -> str:
    close = difflib.get_close_matches(word, list(choices), n=1)
    return f" Did you mean '{close[0]}'?" if close else ""


def _check_type(key: str, value, types: tuple) -> None:
    if not isinstance(value, types) or isinstance(value, bool):
        names = " or ".join("null" if t is type(None) else t.__name__ for t in types)
        raise SettingsError(f"'{key}' must be {names}, not {value!r}")


def load_models(path: Path = MODELS_FILE) -> dict[str, ModelSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = {}
    for name, spec in raw.items():
        try:
            price = spec.get("price_per_mtok") or {}
            models[name] = ModelSpec(name=name, id=spec["id"], input_price=float(price["input"]),
                                     output_price=float(price["output"]))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise SettingsError(f"{path}: model '{name}' needs an id and price_per_mtok input/output ({e})")
    return models


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise SettingsError(f"Override '{text}' must look like key=value")
    key, value = text.split("=", 1)
    key = key.strip()
    if key == "models":
        return key, [m.strip() for m in value.split(",") if m.strip()]
    parsed = yaml.safe_load(value) if value.strip() else None   # "10" -> 10, "true" -> True, "null" -> None
    return key, parsed


def _pick_models(names: list, available: dict[str, ModelSpec]) -> list[ModelSpec]:
    if not names:
        raise SettingsError("No models chosen: set `models:` in the suite or -p models=...")
    picked = []
    for n in names:
        if n not in available:
            raise SettingsError(f"Unknown model '{n}'.{_suggest(n, available)} "
                                f"Models in configs/models.yaml: {', '.join(available)}")
        picked.append(available[n])
    return picked


def resolve(suite_file, overrides: list[str] | None = None, models_file: Path = MODELS_FILE) -> Settings:
    """Read the suite, apply overrides, validate everything. Raises SettingsError on any problem."""
    overrides = list(overrides or [])
    path = Path(suite_file)
    if not path.exists():
        raise SettingsError(f"Suite file not found: {path}")
    suite = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    unknown = set(suite) - SUITE_KEYS
    if unknown:
        key = sorted(unknown)[0]
        raise SettingsError(f"{path}: unknown top-level key '{key}'.{_suggest(key, SUITE_KEYS)}")
    if not suite.get("benchmarks"):
        raise SettingsError(f"{path}: needs a `benchmarks:` section")

    run = dict(RUN_DEFAULTS)
    for key, value in (suite.get("defaults") or {}).items():
        if key not in RUN_DEFAULTS:
            raise SettingsError(f"{path}: unknown setting '{key}' in defaults.{_suggest(key, RUN_DEFAULTS)}")
        run[key] = value

    benchmarks = {}
    for name, params in suite["benchmarks"].items():
        if name not in BENCHMARKS:
            raise SettingsError(f"{path}: unknown benchmark '{name}'.{_suggest(name, BENCHMARKS)}")
        allowed = BENCHMARKS[name].params
        merged = dict(allowed)
        for key, value in (params or {}).items():
            if key not in allowed:
                raise SettingsError(f"{path}: benchmark '{name}' has no parameter '{key}'.{_suggest(key, allowed)}")
            merged[key] = value
        benchmarks[name] = {**merged, **BENCHMARKS[name].fixed}      # recorded in settings.json like the rest

    model_names = list(suite.get("models") or [])
    for text in overrides:                              # the command line wins over the suite
        key, value = _parse_override(text)
        if key == "models":
            model_names = value
        elif "." in key:
            bench, param = key.split(".", 1)
            if bench not in benchmarks:
                raise SettingsError(f"Override '{text}': benchmark '{bench}' isn't in this suite.{_suggest(bench, benchmarks)}")
            if param not in BENCHMARKS[bench].params:
                raise SettingsError(f"Override '{text}': '{bench}' has no parameter '{param}'.{_suggest(param, BENCHMARKS[bench].params)}")
            benchmarks[bench][param] = value
        elif key in RUN_DEFAULTS:
            run[key] = value
        else:
            raise SettingsError(f"Unknown setting '{key}'.{_suggest(key, list(RUN_DEFAULTS) + ['models'])}")

    for key, value in run.items():
        _check_type(key, value, RUN_TYPES[key])
    if run["limit"] is not None and run["limit"] < 1:
        raise SettingsError("'limit' must be 1 or more, or null for the whole benchmark")
    if run["epochs"] < 1 or run["max_connections"] < 1:
        raise SettingsError("'epochs' and 'max_connections' must be 1 or more")

    available = load_models(models_file)
    judges = {name: _pick_models([params["judge"]], available)[0]
              for name, params in benchmarks.items() if "judge" in params}
    return Settings(
        suite=suite.get("name") or path.stem,
        description=suite.get("description", ""),
        models=_pick_models(model_names, available),
        run=run,
        benchmarks=benchmarks,
        suite_file=str(path),
        overrides=overrides,
        judges=judges,
    )
