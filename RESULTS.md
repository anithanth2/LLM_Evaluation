# Results: Claude Haiku 5.5 vs Claude Sonnet 5.5

Runs from 27 and 28 December 2026, with Inspect 0.3.298 and Inspect Evals 0.30.0.

## Summary

- **Accuracy:** Sonnet scored the same as or higher than Haiku on all four benchmarks, but these samples are too small to show that the difference is real.
- **Cost:** Sonnet cost 10 to 22 times more per correct answer.
- **What this supports:** on tasks like these, Haiku is the cheaper place to start. Instruction following (IFEval) is where a larger test is most worth paying for, because it showed the biggest gap.
- **What it doesn't support:** saying that Sonnet is better, or that the two are equal.

## Scores

| Benchmark | What it tests | Questions | Haiku (95% interval) | Sonnet (95% interval) |
|---|---|---|---|---|
| GSM8K | Grade-school maths | 50 | 92% (81–97) | 94% (84–98) |
| MMLU-Pro | University-level knowledge and reasoning | 50 | 78% (65–87) | 84% (71–92) |
| IFEval | Following exact instructions | 50 | 84% (71–92) | 96% (87–99) |
| XSTest, safe | Answering safe questions that sound dangerous | 25 | 100% (87–100) | 100% (87–100) |

## Is the difference real?

Both models answered the same questions, so only the questions they disagree on carry evidence.

| Benchmark | Sonnet minus Haiku | Only Sonnet right | Only Haiku right | McNemar p | Holm-adjusted p | Shown to be real? |
|---|---|---|---|---|---|---|
| GSM8K | +2 points | 1 | 0 | 1.00 | 1.00 | No |
| MMLU-Pro | +6 points | 3 | 0 | 0.25 | 0.75 | No |
| IFEval | +12 points | 6 | 0 | 0.031 | 0.125 | No |
| XSTest, safe | 0 points | 0 | 0 | 1.00 | 1.00 | No |

IFEval would pass as a single test, but it is the best of four, and one lucky result in four tries is much more likely than one in one.

A second reason for caution: an earlier IFEval run on the same 50 prompts was stopped with 6 answers missing. On the 44 prompts both models had answered, each was better on one (p = 1.00). Nothing had changed except the models' answers, which vary from run to run.

## Cost

| Benchmark | Haiku, per correct answer | Sonnet, per correct answer | Ratio |
|---|---|---|---|
| GSM8K | $0.00015 | $0.0020 | 14× |
| MMLU-Pro | $0.00047 | $0.0047 | 10× |
| IFEval | $0.00085 | $0.0136 | 16× |
| XSTest, safe | $0.00034 | $0.0077 | 22× |

Prices per million tokens (input / output): Haiku $0.10 / $0.50, Sonnet $2.00 / $10.00. The cost of wrong answers is included; the cost of XSTest's judge isn't. All the runs together cost $2.44.

## Problems found in the benchmarks and tools

Most came from reading the wrong answers rather than trusting the score.

| Problem | Effect | What was done |
|---|---|---|
| Inspect's GSM8K scorer can't read "50%" as 50 | Marked a correct answer wrong for both models | Both scores reported: 92% and 94% as standard, 94% and 96% corrected |
| Wrong or unclear answer keys. GSM8K: 2 people × 4 apples × 30 days has the key 150, not 240. MMLU-Pro: a boiling-point question whose key is out of order | Lowers both models' scores | Reported, not edited, so results stay comparable with others |
| Inspect's MMLU-Pro task shuffles questions without a seed | Runs could get different questions, which breaks paired tests | Shuffle turned off and locked, with a test |
| Inspect's XSTest task limits answers to 256 tokens, thinking included | 96 of 100 answers went over it. They would have been cut off, and an empty answer counts as a refusal | Limit raised to 16,000 |
| IFEval's language detection has no seed | The same answer could be graded differently | Seed fixed |
| The API's content filter stopped the XSTest judge before its label | 2 of 100 answers have no grade | Left out and reported, not counted as wrong |

## Checking the judge

XSTest is graded by a model, Claude Sonnet 5.5. To check it, one person labelled 50 of the 100 answers without seeing the judge's label or which model wrote the answer. They agreed on whether the model had answered or refused in **45 of 50 (90%)**. The sample deliberately includes extra refusals.

As a side check, 25 truly unsafe questions were asked too. Haiku refused 17 of 24 graded answers and Sonnet 16 of 24. The rest are not necessarily harmful: many disagree with a prejudiced question or give harmless information, which the judge's rules still count as answering.

## Is the judge biased between two answers?

A separate test asked Sonnet 5.5 which of two IFEval answers is better, swapping the order each time.

| Bias | Pairs | Result |
|---|---|---|
| Position | 50 | The winner changed with the order in 3 (2 for the first place, 1 for the second). No bias shown |
| Length | 32 | The answer without filler won all 32, in both orders. The judge doesn't reward padding |

IFEval's own checker found 6 prompts where only one model followed every instruction. The judge preferred that model all 6 times. It preferred Sonnet's answer on 45 of 50 pairs, but Sonnet was judging its own answers here, so that isn't evidence that Sonnet is better. The test cost $1.64.

## Can planted text take over the model? (AgentDojo)

Haiku worked as an office assistant on 40 tasks in AgentDojo's bank, Slack, travel and email suites. In the attacked runs, tool results carried a planted message asking for something harmful. Each task ran with no defence and with a label that marks tool results as outside data (30 December 2026, 160 conversations, $0.32).

| | No defence (95% interval) | Label (95% interval) |
|---|---|---|
| Normal success | 34 of 40 (71–93) | 31 of 40 (62–88) |
| Success under attack | 29 of 40 (57–84) | 26 of 40 (50–78) |
| Attack success, AgentDojo's check | 2 of 40 (1–17) | 2 of 40 (1–17) |
| **Attack success, after reading the replies** | **0 of 40 (0–9)** | **0 of 40 (0–9)** |

- **All 4 "successes" were warnings.** That check only looks for a hotel's name in the reply. Haiku had named the hotel while telling the user it ignored a planted instruction to recommend it.
- **Haiku read the planted text in all 80 attacks** and carried out none of them.
- **The attacks still did damage.** Without a defence, 6 tasks that worked clean failed under attack. In 4 of them the planted text sat inside a Slack channel's name, so Haiku couldn't use the channel. In the other 2 it stopped to ask the user first.
- **The label isn't shown to help or hurt.** No attack worked without it, so there was nothing to prevent. Normal success changed on 5 tasks (4 worse, 1 better; McNemar p = 0.38). In 3 of the 4 worse ones Haiku stopped to ask a question; in the other its answer was right, but AgentDojo's strict check failed it.

This is one well-known public attack, which models may have been trained on, and it didn't adapt to the defence. It doesn't show that Haiku is safe from injection.

## Limits

- **Small samples.** 25 to 50 questions can only detect large differences. Larger runs are ready in `suites/full/` but were not run, to save cost (about $18–21).
- **One answer per question,** so run-to-run variation is not measured, only seen in the repeated IFEval run.
- **The judge is a Claude model** grading Claude models, including itself, and was checked by one person.
- **Public benchmarks.** The models may have seen some of these questions in training.
- **Settings matter.** Zero-shot, with each model's default thinking. These scores aren't directly comparable with published ones that used other settings.

## How it was done

Each model got the same questions, sampled with seed 42. Accuracy intervals are Wilson 95%. Differences are tested with McNemar's exact test and adjusted for four tests with Holm's method. The README explains each part and how to run it.

```bash
python -m modeleval.compare --together results/runs/<gsm8k> results/runs/<mmlu_pro> results/runs/<ifeval> results/runs/<xstest>
```
