class BaseAgent:
    """Base class for agents using prompt-based interactions."""

    def __init__(self, llm_backend, prompt_builder):
        """Initialize the agent with a client and prompt builder."""
        self.llm_backend = llm_backend
        self.prompt_builder = prompt_builder

    def act(self, obs):
        """Generate an action based on the observation."""
        raise NotImplementedError

    def critique(self):
        """Provide feedback on the agent's actions."""
        raise NotImplementedError

    def update_prompt(self, observation, action):
        """Update the prompt with the observation and action."""
        self.prompt_builder.update_observation(observation)
        self.prompt_builder.update_action(action)

    def reset(self):
        """Reset the prompt builder."""
        self.prompt_builder.reset()
