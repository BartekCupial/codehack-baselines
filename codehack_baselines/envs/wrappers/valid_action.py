import gymnasium as gym


class ValidAction(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.orig_env_reward = 0.0

    def reset(self, **kwargs):
        self.orig_env_reward = 0.0
        return super().reset(**kwargs)

    def step(self, action):
        valid_action = self.env.check_action_validity(action)
        obs, reward, term, trun, info = super().step(valid_action)
        self.orig_env_reward += reward

        # If the action was invalid, add a note to the observation.
        if valid_action != action:
            obs["text"]["long_term_context"] = (
                f"\n\nYour previous action was invalid. Defaulted to: {valid_action}\n"
                + obs["text"]["long_term_context"]
            )

        info["valid_action"] = valid_action

        # TODO: we could add reward shaping here by adding negative reward each time our agent makes incorrect action
        # reward += self._reward_shaping(info, done)

        if term or trun:
            true_objective = self.orig_env_reward
            info["true_objective"] = true_objective

        return obs, reward, term, trun, info
