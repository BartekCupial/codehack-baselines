from ..prompt_builder import create_prompt_builder


class AgentFactory:
    """Factory class for creating agents based on configuration.

    The `AgentFactory` class is responsible for initializing the appropriate agent type
    based on the provided configuration, which includes setting up the LLM client and
    prompt builder.
    """

    def __init__(self, llm_backend, config):
        """Initialize the AgentFactory with configuration settings.

        Args:
            config (omegaconf.DictConfig): Configuration object containing settings for the agent and client.
        """
        self.llm_backend = llm_backend
        self.config = config

    def create_agent(self):
        """Create an agent instance based on the agent type specified in the configuration.

        The function uses the `config.agent.type` attribute to determine which agent to create.

        Returns:
            Agent: An instance of the selected agent type, configured with the client and prompt builder.

        Raises:
            ValueError: If an unknown agent type is specified in the configuration.
        """
        prompt_builder = create_prompt_builder(self.config.agent)

        if self.config.agent.type == "naive":
            from .naive import NaiveAgent

            return NaiveAgent(self.llm_backend, prompt_builder, self.config)
        elif self.config.agent.type == "dummy":
            from .dummy import DummyAgent

            return DummyAgent(self.llm_backend, prompt_builder, self.config)
        elif self.config.agent.type == "random":
            from .random_agent import RandomAgent

            return RandomAgent(self.llm_backend, prompt_builder, self.config)
        elif self.config.agent.type == "codehack":
            from .codehack import CodeHackAgent

            return CodeHackAgent(self.llm_backend, prompt_builder, self.config)

        else:
            raise ValueError(f"Unknown agent type: {self.config.agent.type}")
