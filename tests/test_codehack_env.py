import random

from codehack_baselines.envs.codehack.codehack_env import make_codehack_env
from tests.helpers import make_smoke_config


def test_codehack_env_reset_and_step(tmp_path):
    config = make_smoke_config(tmp_path)
    env = make_codehack_env(
        env_name="codehack",
        task="NetHackScore-v0",
        config=config,
        render_mode=None,
    )

    try:
        obs, info = env.reset()
        action = random.choice(list(env.action_str_desc_map.keys()))
        obs, reward, term, trun, info = env.step(action)

        assert "text" in obs
        assert isinstance(reward, float)
        assert isinstance(term, bool)
        assert isinstance(trun, bool)
        assert isinstance(info, dict)
    finally:
        env.close()
