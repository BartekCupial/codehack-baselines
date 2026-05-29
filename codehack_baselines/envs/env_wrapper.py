import gymnasium as gym


class EnvWrapper(gym.Wrapper):
    """
    A wrapper class for gym environments to standardize interactions across different environments.
    It provides additional functionalities, such as handling specific observation processing,
    managing action validity, retrieving instruction prompts, and tracking failed action candidates.
    """

    def __init__(self, env, env_name, task_name, instruction_prompt_kwargs: dict = None):
        super().__init__(env)
        self.env_name = env_name
        self.task_name = task_name
        self.instruction_prompt_kwargs = instruction_prompt_kwargs if instruction_prompt_kwargs is not None else {}
        self.failed_candidates = []

    @property
    def max_steps(self):
        return self.env.max_steps

    @property
    def num_actions(self):
        return len(self.actions)

    @property
    def actions(self):
        # This property should return the list of available actions
        return list(self.env.action_str_desc_map.keys())

    def get_text_action(self, action):
        return self.env.get_text_action(action)

    def get_instruction_prompt(self, instructions=None):
        if self.env_name != "codehack":
            raise ValueError(f"Unknown environment: {self.env_name}. Only 'codehack' is supported.")

        from codehack_baselines.envs.codehack import get_instruction_prompt

        return get_instruction_prompt(self.env, self.task_name, **self.instruction_prompt_kwargs)

    def check_action_validity(self, candidate_action):
        valid_action = None
        if candidate_action in self.env.language_action_space:
            valid_action = candidate_action
        else:
            valid_action = self.env.default_action
            self.failed_candidates.append(candidate_action)
        return valid_action

    def get_stats(self):
        return self.env.get_stats()
