import os
from typing import Optional

import codehack.envs.minihack.envs  # noqa: F401
import gymnasium as gym
import minihack  # NOQA: F401
import nle  # NOQA: F401
import nle_progress  # NOQA: F401
from codehack.utils.utils import get_function_by_name
from codehack.wrappers import CodeHackWrapper, NoProgressFeedback, SaveOnException
from gymnasium import registry
from nle import nethack
from nle_progress import NLEProgressWrapper
from nle_utils.wrappers import (
    AutoEscCallItem,
    AutoMore,
    AutoRender,
    AutoSeed,
    FinalStatsWrapper,
    NoProgressAbort,
    TaskRewardsInfoWrapper,
)

from codehack_baselines.envs.codehack.instruction_prompt import get_task_primitives
from codehack_baselines.envs.wrappers import LanguageWrapper, NLEImageTTYRender

NETHACK_ENVS = [env_spec.id for env_spec in registry.values() if "NetHack" in env_spec.id]
MINIHACK_ENVS = [env_spec.id for env_spec in registry.values() if env_spec.id.startswith("MiniHack")]
CUSTOM_ENVS = [env_spec.id for env_spec in registry.values() if env_spec.id.startswith("CustomMiniHack")]


def make_codehack_env(env_name, task, config, render_mode: Optional[str] = None):
    codehack_kwargs = config.envs.codehack_kwargs

    observation_keys = (
        "message",
        "blstats",
        "tty_chars",
        "tty_colors",
        "tty_cursor",
        # ALSO AVAILABLE (OFF for speed)
        # "specials",
        # "colors",
        # "chars",
        "glyphs",
        "inv_glyphs",
        "inv_strs",
        "inv_letters",
        "inv_oclasses",
    )

    # NetHack options
    options = []
    for option in nethack.NETHACKOPTIONS:
        if option == "autopickup" and not codehack_kwargs.autopickup:
            options.append("!autopickup")
            continue
        options.append(option)

    if not codehack_kwargs.pet:
        options += ("pettype:none",)

    kwargs = dict(
        observation_keys=observation_keys,
        penalty_step=codehack_kwargs.penalty_step,
        penalty_time=codehack_kwargs.penalty_time,
        penalty_mode=codehack_kwargs.fn_penalty_step,
        savedir=codehack_kwargs.savedir,
        save_ttyrec_every=codehack_kwargs.save_ttyrec_every,
        actions=nethack.ACTIONS,
        options=options,
    )

    param_mapping = {
        "max_episode_steps": codehack_kwargs.max_episode_steps,
        "character": codehack_kwargs.character,
        "allow_all_yn_questions": codehack_kwargs.allow_all_yn_questions,
        "allow_all_modes": codehack_kwargs.allow_all_modes,
    }

    for param_name, param_value in param_mapping.items():
        if param_value is not None:
            kwargs[param_name] = param_value

    env = gym.make(task, render_mode=render_mode, **kwargs)
    # NOTE: we have to set max_episode_steps manually since gym doesn't pass it down to the environment
    # and uses TimeLimit wrapper instead.
    env.unwrapped._max_episode_steps = codehack_kwargs.max_episode_steps
    env = AutoRender(env)
    env = AutoSeed(env)
    env = NoProgressAbort(env, no_progress_timeout=codehack_kwargs.no_progress_timeout)
    env = NLEProgressWrapper(env, progression_on_done_only=False)
    env = TaskRewardsInfoWrapper(env, done_only=False)
    env = FinalStatsWrapper(env, done_only=False)

    env = AutoMore(env)
    env = AutoEscCallItem(env)

    strategies = []
    for strategy_name in codehack_kwargs.strategies:
        strategy_func = get_function_by_name(codehack_kwargs.strategies_loc, strategy_name)
        strategies.append(strategy_func)

    panics = []
    for panic_name in codehack_kwargs.panics:
        panic_func = get_function_by_name(codehack_kwargs.panics_loc, panic_name)
        panics.append(panic_func)

    env = CodeHackWrapper(
        env,
        strategies,
        panics,
        max_strategy_steps=codehack_kwargs.max_strategy_steps,
        gamma=config.train.gamma,
        primitives=[] if not codehack_kwargs.primitives else get_task_primitives(task),
        no_strategy_progress_timeout=codehack_kwargs.no_strategy_progress_timeout,
    )
    env = NoProgressFeedback(env)
    # env = NoProgressScoutAbort(env)

    if codehack_kwargs.save_on_exception:
        failed_game_path = os.path.join(config.exp_manager.output_dir, "failed_games")
        monitor_path = os.path.join(config.exp_manager.output_dir, "monitor")
        env = SaveOnException(
            env, failed_game_path=failed_game_path, monitor=codehack_kwargs.monitor, monitor_path=monitor_path
        )

    env = LanguageWrapper(env, use_map_description=codehack_kwargs.use_map_description)

    if config.envs.env_kwargs.record_videos:
        env = NLEImageTTYRender(env)

    return env
