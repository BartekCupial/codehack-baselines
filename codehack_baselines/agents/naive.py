import re

from vllm import SamplingParams

from codehack_baselines.agents.base import BaseAgent

ACT_INSTRUCTION = """
<|ACT_INSTRUCTION|>
You must choose exactly one of the listed actions and output it strictly in the following format:

<|ACTION|>YOUR_CHOSEN_ACTION<|END|>

Replace YOUR_CHOSEN_ACTION with the chosen action. Output no other text, explanation, or reasoning.
<|END|>
""".strip()


class NaiveAgent(BaseAgent):
    """Minimal prompt-following agent that asks the model for one action."""

    def __init__(self, llm_backend, prompt_builder, config):
        super().__init__(llm_backend, prompt_builder)
        self.config = config
        self.act_sampling_params = SamplingParams(**config.agent.actor.sampling_params)

    async def act(self, obs, prev_action=None):
        self.prompt_builder.update_action(prev_action)
        self.prompt_builder.update_observation(obs)

        messages = self.prompt_builder.get_prompt()

        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"].append({"type": "text", "text": ACT_INSTRUCTION})

        output, action_token_ids, prompt_token_ids, logprob, input_prompt, total_num_output_tokens = (
            await self.llm_backend.chat(conversation=messages, sampling_params=self.act_sampling_params)
        )
        parsed_action = self._extract_action(output)

        return (
            output,
            parsed_action,
            parsed_action,
            action_token_ids,
            prompt_token_ids,
            logprob,
            input_prompt,
            total_num_output_tokens,
        )

    def _extract_action(self, answer):
        """Extracts the ACTION tag from the response.

        Args:
            answer: The response text from the LLM.

        Returns:
            str: The sanitized response containing just the extracted action.
        """
        completion_text = answer

        action_match = re.search(r"<\|ACTION\|>(.*?)<\|END\|>", completion_text, re.DOTALL)
        if action_match:
            extracted_action = action_match.group(1).strip()
        else:
            extracted_action = completion_text.strip()

        return extracted_action
