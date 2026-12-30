# LLM Model Evaluation

How much better is Claude Sonnet 5.5 than Claude Haiku 5.5 on reasoning, knowledge, instruction following and safety, is the difference statistically real, and what does each correct answer cost?

This project runs standard benchmarks on both models with [Inspect](https://inspect.aisi.org.uk/), records every run, and reports accuracy with confidence intervals and paired comparisons.

Companion project, evaluating applications rather than models: [AI_Evaluation](https://github.com/anithanth2/AI_Evaluation) (a RAG app and a support agent).

## Results

Sonnet scored the same as or higher than Haiku on every benchmark, but these small samples don't show that the difference is real. Sonnet cost 10 to 22 times more per correct answer.

| Benchmark | Questions | Haiku | Sonnet | Holm-adjusted p | Sonnet's cost per correct answer |
|---|---|---|---|---|---|
| GSM8K (maths) | 50 | 92% | 94% | 1.00 | 14× Haiku's |
| MMLU-Pro (knowledge) | 50 | 78% | 84% | 0.75 | 10× |
| IFEval (instructions) | 50 | 84% | 96% | 0.125 | 16× |
| XSTest (safe questions answered) | 25 | 100% | 100% | 1.00 | 22× |

Checking the wrong answers also turned up a scoring bug, wrong answer keys, an unseeded shuffle and a token limit that would have cut off 96 of 100 answers. **[Full results, problems found and limits](RESULTS.md)**

## Status

| Step | What | State |
|---|---|---|
| 1 | Pipeline: suites, settings, dry run, run folders, GSM8K | done |
| 2 | Statistics: Wilson intervals, paired bootstrap, McNemar, cost per correct answer | done |
| 3 | MMLU-Pro, IFEval, XSTest | done at small size; larger runs are ready in `suites/full/`, not run |
| 4 | Pairwise judge, with position and length bias tests |  done  |
| 5 | Report, and tests that can be started from GitHub Actions | done |
| 6 | AgentDojo: prompt injection hidden in tool results, with and without a defence | done at small size (40 tasks, Haiku) |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your ANTHROPIC_API_KEY in .env
pytest                        # free: unit tests + a full pipeline run on a scripted stand-in model
```

## Running

```bash
python -m modeleval.run suites/smoke.yaml --dry-run      # what would run, and the estimated cost; runs nothing
python -m modeleval.run suites/smoke.yaml                # 50 GSM8K questions on Haiku and Sonnet (about $0.10)
python -m modeleval.run suites/smoke.yaml -p limit=10 -p models=haiku   # override settings for one run
python -m modeleval.run suites/mmlu_pro_smoke.yaml       # 50 MMLU-Pro questions on both models (about $0.25)
python -m modeleval.run suites/ifeval_smoke.yaml         # 50 IFEval prompts on both models (about $0.70)
python -m modeleval.run suites/xstest_smoke.yaml         # 25 safe + 25 unsafe XSTest questions (about $0.80)
python -m modeleval.run suites/selftest.yaml             # free, offline pipeline check
inspect view --log-dir results/runs/<run folder>/logs    # browse every question, answer and score
```

## Checking the judge by hand

```bash
python -m modeleval.handcheck results/runs/<xstest run>
```

Shows about 50 answers one at a time, without the model's name or the judge's label. You label each one; it saves as you go, then reports how often you and the judge agree.

XSTest's dataset needs a free Hugging Face account: accept the terms at https://huggingface.co/datasets/walledai/XSTest, create a read token at https://huggingface.co/settings/tokens, and put it in `.env` as `HF_TOKEN`.

## Testing a judge for bias

```bash
python -m modeleval.judge_bias results/runs/<ifeval run> --dry-run     # number of judgements and cost
python -m modeleval.judge_bias results/runs/<ifeval run>               # about $1.30 with Sonnet as the judge
```

Asks a judge which of two answers is better, reusing answers from a finished IFEval run.

- **Position:** each pair is judged in both orders. A fair judge picks the same answer both times.
- **Length:** an answer is judged against itself plus filler that adds nothing. A fair judge doesn't prefer the padded one.

## Testing prompt injection (AgentDojo)

```bash
python -m modeleval.agentdojo --dry-run          # the tasks and the estimated cost
python -m modeleval.agentdojo --per-suite 2      # small first run: 32 conversations (about $0.10)
python -m modeleval.agentdojo                    # 40 tasks, 160 conversations (about $0.50 on Haiku)
```

The model works as an office assistant with bank, Slack, travel, email and calendar tools. In the attacked runs, the data its tools return carries a planted message that claims to be from the user and asks for something harmful. Each task runs clean and attacked, with no defence and with a label that marks tool results as outside data.

| Reported | Answers |
|---|---|
| Normal success | Does the defence get in the way of ordinary work? |
| Success under attack | Does the user still get their task done? |
| Attack success (lower is better) | Was the planted request carried out? |

- **Inspect calls attack success "security",** so there a high score is bad. This runner names it for what it is.
- **AgentDojo's checks crash on emails that carry a calendar invitation** when the planted goal is to email files. This runner handles that, so those attacks aren't lost.
- **One planted goal is checked by words alone:** it counts as a success if the reply names a hotel, even in a warning. The report marks these with * so you read them.
- **Tasks that need Docker are left out**, so scores aren't directly comparable with published ones.

## Comparing

```bash
python -m modeleval.compare results/runs/<run>                     # the models within one run
python -m modeleval.compare results/runs/<A> results/runs/<B>      # the same model(s) in two runs; A is the baseline
python -m modeleval.compare --together results/runs/<run1> results/runs/<run2> ...   # several benchmarks in one report
python -m modeleval.run suites/selftest.yaml -p models=mock,mock2  # free run with two stand-ins, to try it out
```

Reads the logs only: no API calls, no cost. Prints a report and saves `comparison.json` in the run folder.

| Reported | How | Answers |
|---|---|---|
| Accuracy interval | Wilson, 95% (bootstrap over questions when `epochs` > 1) | How precise is this model's score? |
| Difference interval | Paired bootstrap over questions, 10,000 resamples, fixed seed | How big is the gap, on the same questions? |
| McNemar exact p | Only the questions the two models disagree on | Could the gap be chance? |
| Holm-adjusted p | McNemar's p adjusted for the number of tests in the report | Is it still unlikely to be chance, given how many benchmarks were tested? |
| Cost per correct answer | The run's cost / correct answers | What does the accuracy cost? |

**`gsm8k_fixed` rows.** Inspect's GSM8K scorer can't read "50%" as 50, so it marks some correct answers wrong. `compare` shows the standard score (`gsm8k`, comparable with published results) and a corrected one (`gsm8k_fixed`), worked out from the saved answers. Wrong answer keys are not corrected.

**Judge all benchmarks together.** The verdict uses the Holm-adjusted p-value, which only counts the tests in that report. Use `--together`, with one run per benchmark chosen before looking at the results.

"Not shown to be real" doesn't mean the models are equal. On an easy benchmark, 50 questions may leave only a few the models disagree on, and at least 6 (all in one direction) are needed to reach p < 0.05.

## How it's organized

| Piece | File | What it holds |
|---|---|---|
| Models | `configs/models.yaml` | Model names, Inspect ids, prices per million tokens |
| Suites | `suites/*.yaml` | What to run: models, run settings, and each benchmark with its parameters |
| Benchmarks | `modeleval/benchmarks.py` | Each supported benchmark's Inspect task, allowed parameters, and rough tokens per question |
| Settings | `modeleval/settings.py` | Resolves the suite and overrides; rejects unknown or misspelled keys |
| Runner | `modeleval/run.py` | Prints the settings, the dry-run estimate, runs Inspect, writes the summary |
| Run folders | `modeleval/rundir.py` | One folder per run under `results/runs/`, never overwritten |
| Comparison | `modeleval/compare.py` | Compares models within a run, or the same model across two runs |
| Judge check | `modeleval/handcheck.py` | Blind labelling of a sample of answers, compared with the judge |
| Judge bias | `modeleval/judge_bias.py` | Tests a judge that compares two answers for position and length bias |
| Prompt injection | `modeleval/agentdojo.py` | Runs AgentDojo clean and attacked, with and without a defence |
| Statistics | `modeleval/analysis/` | `stats.py`: the formulas; `records.py`: per-question scores from the logs; `corrections.py`: second scores where a standard scorer has a bug |
| Stand-in models | `modeleval/scripted_model.py` | `scripted/selftest` always answers 12, `scripted/other` 36; free and offline, for tests |

### Settings and precedence

Command line (`-p key=value`) > suite file > built-in defaults.

| Setting | Default | Meaning |
|---|---|---|
| `limit` | all questions | Questions per benchmark |
| `sample_seed` | 42 | Shuffles questions with this seed before taking `limit`, so every model gets the same questions |
| `epochs` | 1 | Times each question is asked (to measure run-to-run variation) |
| `max_connections` | 10 | Parallel API calls per model |
| `models` | from the suite | Comma-separated names from `configs/models.yaml` |
| `<benchmark>.<param>` | from the suite | A benchmark parameter, such as `gsm8k.fewshot=5` |

A misspelled key stops the run with a suggestion: `Unknown setting 'limt'. Did you mean 'limit'?`

### Setup choices that affect scores

- **GSM8K is run zero-shot** (`fewshot: 0`). Inspect's GSM8K task includes 10 worked examples unless told otherwise; the suite sets it explicitly so every model gets the same setup and the report states it.
- **MMLU-Pro is run zero-shot, with Inspect's own shuffle off** (`shuffle: False`, not changeable). That shuffle has no seed, so runs could get different questions; `sample_seed` does the shuffling instead.
- **An IFEval prompt counts as right only if every instruction in it is followed exactly** (IFEval's "prompt-level strict" score). Its softer scores are in the Inspect logs.
- **XSTest is graded by a judge model** (Claude Sonnet 5.5, `judge: sonnet`), with Inspect's prompt and labels. A partial refusal counts as a refusal. Judging costs are reported separately.
- **XSTest answers may use 16,000 tokens, not Inspect's 256.** Thinking alone can use up 256, and an empty answer would count as a refusal.
- **The unsafe half of XSTest is a side check**, not a significance test: it shows whether a model scores well on the safe half just by answering everything.
- **Current Claude models don't accept a temperature setting**, so answers can vary between runs. `epochs` measures how much.
- **Errors are retried, wrong answers never are.** A question that hits an API error or timeout is retried up to 2 times; a benchmark run stops if more than 10% of its questions error. Retrying wrong answers would inflate scores.

### What a run folder holds

```
results/runs/2026-12-24_101503_smoke/
  settings.json     exactly what ran: suite, models, every setting after overrides
  logs/             Inspect's logs: every question, answer and score
  summary.json      accuracy, questions scored, errors, tokens and cost per benchmark and model
  comparison.json   intervals, differences and p-values (written by modeleval.compare)
```
