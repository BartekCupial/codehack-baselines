import gymnasium as gym

from codehack_baselines.envs.spaces import Strings


class ActionFrequency(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def reset(self, **kwrgs):
        obs, info = self.env.reset(**kwrgs)

        self.action_frequency = [0] * (self.env.num_actions)
        info["action_frequency"] = self.action_frequency

        return obs, info

    def step(self, action):
        obs, rew, term, trun, info = self.env.step(action)

        action_idx = (
            self.env.language_action_space.map(action)
            if isinstance(self.env.language_action_space, Strings)
            else self.env.language_action_space.index(action)
        )
        self.action_frequency[action_idx] += 1

        if term or trun:
            episode_extra_stats = info.get("episode_extra_stats", {})
            episode_extra_stats["action_frequency"] = self.action_frequency

            info["episode_extra_stats"] = episode_extra_stats

        return obs, rew, term, trun, info
