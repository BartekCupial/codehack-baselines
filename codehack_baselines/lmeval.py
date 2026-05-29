from typing import List

import lm_eval
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from vllm import SamplingParams


@register_model("vllm-wrapper")
class LMEvalWrapper(LM):
    def __init__(self, llm_backend, config):
        super().__init__()
        self.llm_backend = llm_backend
        self.act_sampling_params = SamplingParams(**config.agent.actor.sampling_params)

    def loglikelihood(self, requests):
        pass

    def loglikelihood_rolling(self, requests):
        pass

    def generate_until(self, requests: List[dict]) -> List[str]:
        responses = []
        for request in requests:
            prompt = request.args[0]  # First element of args tuple is the prompt

            # Use prompt with your generation logic
            messages = [{"role": "user", "content": prompt}]

            response, *_ = self.llm_backend.generate(conversation=messages, sampling_params=self.act_sampling_params)

            responses.append(response.strip())
        return responses

    def tok_encode(self, text: str):
        # Implement tokenization if needed
        return self.llm_backend.tokenizer.encode(text)

    def eval(self):
        eval_results = lm_eval.simple_evaluate(
            model=self,
            tasks=["ifeval"],
            num_fewshot=0,  # Number of few-shot examples to use (set to 0 for zero-shot)
            limit=100,  # Evaluate on first 100 examples for speed
        )

        results = {
            "prompt_level_strict_acc": eval_results["results"]["ifeval"]["prompt_level_strict_acc,none"],
            "inst_level_strict_acc": eval_results["results"]["ifeval"]["inst_level_strict_acc,none"],
            "inst_level_loose_acc": eval_results["results"]["ifeval"]["inst_level_loose_acc,none"],
            "prompt_level_loose_acc": eval_results["results"]["ifeval"]["prompt_level_loose_acc,none"],
        }

        return results
