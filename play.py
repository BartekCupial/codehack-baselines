import logging

import hydra
from omegaconf import DictConfig

from codehack_baselines.envs import make_env

log = logging.getLogger(__name__)


@hydra.main(config_path="codehack_baselines/configs", config_name="config", version_base="1.4")
def main(cfg: DictConfig):
    env = make_env("codehack", "NetHackScore-v0", cfg, csv_filename=None)

    # random.seed(0)
    # np.random.seed(0)
    # torch.manual_seed(0)
    obs, info = env.reset(seed=1294478646)

    bot = env.get_wrapper_attr("bot")
    while True:
        env.render()
        action = input().strip().lower()
        while action not in bot.strategies:
            print("Invalid action. Please try again.")
            action = input().strip().lower()
        strategy = bot.strategies[action]
        print(strategy.__name__)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break


if __name__ == "__main__":
    main()
