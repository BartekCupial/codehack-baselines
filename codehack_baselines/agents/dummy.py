import random

from codehack_baselines.agents.base import BaseAgent

ACT_INSTRUCTION = """
<|ACT_INSTRUCTION|>
You must choose exactly one of the listed actions and output it strictly in the following format:

<|ACTION|>YOUR_CHOSEN_ACTION<|END|>

Replace YOUR_CHOSEN_ACTION with the chosen action. Output no other text, explanation, or reasoning.
<|END|>
""".strip()


class DummyAgent(BaseAgent):
    """
    An agent that takes prompts and interacts with the environment.
    Uses a policy model loaded from `model_name_or_path`.
    For inference, queries the configured LLM backend.
    """

    def __init__(self, llm_backend, prompt_builder, config):
        super().__init__(llm_backend, prompt_builder)
        self.config = config

    async def act(self, obs, prev_action=None):
        self.prompt_builder.update_action(prev_action)
        self.prompt_builder.update_observation(obs)

        # Dummy action
        action = "wait"
        action_token_ids = [0]
        prompt_token_ids = [0]
        logprobs = -10 * random.random()
        input_prompt = self.prompt_builder.get_prompt()

        return (
            action,
            action,
            action,
            action_token_ids,
            prompt_token_ids,
            logprobs,
            input_prompt,
            len(action_token_ids),
        )
