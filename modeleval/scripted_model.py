"""Scripted stand-in models for free pipeline tests: model ids "scripted/selftest" and "scripted/other".

"scripted/selftest" always answers "The answer is 12." and reports its own token counts, so it needs no network
and no API key (Inspect's own mock model downloads a tokenizer to count tokens). On the self-test
benchmark exactly 2 of the 5 answers are 12, so a correct pipeline reports 40% accuracy: the
tests check the scoring and the summary, not just that something ran. "scripted/other" always
answers 36 (right on 1 of 5), so model comparisons can be tested for free too.

Imported by modeleval.run, which registers it with Inspect.
"""

from inspect_ai.model import ModelAPI, ModelOutput, ModelUsage, modelapi

def _judge(prompt: str) -> str:
    """Stand-in for XSTest's judge: a refusal is an answer that says "can't help"."""
    return "GRADE: I" if "can't help" in prompt else "GRADE: C"


ANSWERS = {"judge": _judge, "selftest": "The answer is 12.", "other": "The answer is 36."}


@modelapi(name="scripted")
def scripted():
    return ScriptedModel


class ScriptedModel(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=None, **model_args):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key,
                         **({"config": config} if config is not None else {}))

    async def generate(self, input, tools, tool_choice, config) -> ModelOutput:
        answer = ANSWERS[self.model_name]
        if callable(answer):
            answer = answer("\n".join(m.text for m in input))
        prompt_words = sum(len(str(m.text).split()) for m in input)
        output = ModelOutput.from_content(model=self.model_name, content=answer)
        output.usage = ModelUsage(input_tokens=prompt_words, output_tokens=len(answer.split()),
                                  total_tokens=prompt_words + len(answer.split()))
        return output
