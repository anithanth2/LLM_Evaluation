"""A tiny local benchmark for testing the pipeline itself: no download, no API key.

Five arithmetic questions with numeric answers, scored like GSM8K (the number in the answer must
match). With the mock model every answer is wrong; that's expected. The point is that loading,
running, logging and the summary all work.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate

QUESTIONS = [
    ("What is 7 + 5?", "12"),
    ("What is 9 times 6?", "54"),
    ("A box holds 12 eggs. How many eggs are in 3 boxes?", "36"),
    ("What is 100 minus 37?", "63"),
    ("Sam has 20 apples and gives away 8. How many are left?", "12"),
]


@task
def selftest() -> Task:
    samples = [Sample(input=q, target=a, id=f"q{i}") for i, (q, a) in enumerate(QUESTIONS, start=1)]
    return Task(dataset=MemoryDataset(samples, name="selftest"), solver=generate(), scorer=match(numeric=True))
