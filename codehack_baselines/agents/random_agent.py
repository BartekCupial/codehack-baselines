import random

from codehack_baselines.agents.base import BaseAgent


class RandomAgent(BaseAgent):
    """A lightweight smoke-test agent.

    The runner replaces ``RANDOM_ACTION_SENTINEL`` with an action sampled from
    the current environment's valid language actions.
    """

    RANDOM_ACTION_SENTINEL = "__random_action__"

    def __init__(self, llm_backend, prompt_builder, config):
        super().__init__(llm_backend, prompt_builder)
        self.config = config

    async def act(self, obs, prev_action=None):
        self.prompt_builder.update_action(prev_action)
        self.prompt_builder.update_observation(obs)

        input_prompt = self.prompt_builder.get_prompt()
        agent_output_text = self.RANDOM_ACTION_SENTINEL
        agent_output_text_token_ids = [0]
        prompt_token_ids = [0]
        logprob = -random.random()

        return (
            agent_output_text,
            agent_output_text,
            self.RANDOM_ACTION_SENTINEL,
            agent_output_text_token_ids,
            prompt_token_ids,
            logprob,
            input_prompt,
            len(agent_output_text_token_ids),
        )
