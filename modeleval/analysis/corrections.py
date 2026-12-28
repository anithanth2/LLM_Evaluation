"""Second scores for benchmarks whose standard scorer has a known bug.

The standard score is always reported too, and stays the one to compare with published results.
Corrected scores are worked out from the saved answers, so they need no new model calls.

gsm8k: Inspect's match(numeric=True) doesn't see "50%" as a number. It skips it and takes an earlier
number from the working instead, so a correct "ANSWER: 50%" is marked wrong. The fix removes percent
signs and then applies the same Inspect scorer to every answer, whichever way that changes the result.
Wrong answer keys are not corrected.
"""

import asyncio
import re
from types import SimpleNamespace

PERCENT = re.compile(r"\s*\\?%")       # "50%", "50 %" and LaTeX "50\%"


async def _gsm8k(answers: list[tuple]) -> list[bool]:
    from inspect_ai.scorer import Target, match

    score = match(numeric=True)
    right = []
    for text, target in answers:
        state = SimpleNamespace(output=SimpleNamespace(completion=PERCENT.sub(" ", text)))   # all that match() reads
        right.append((await score(state, Target(target))).value == "C")
    return right


CORRECTIONS = {
    "gsm8k": (_gsm8k, "percent signs ignored, because Inspect's scorer can't read '50%' as 50"),
}


def corrected_scores(benchmark: str, answers: list[tuple]) -> list[bool] | None:
    """answers: (model's full answer, expected answer) pairs. None if the benchmark has no correction."""
    if benchmark not in CORRECTIONS:
        return None
    return asyncio.run(CORRECTIONS[benchmark][0](answers))
