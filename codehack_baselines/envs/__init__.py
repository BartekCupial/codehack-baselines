from pathlib import Path

from codehack_baselines.envs.env_wrapper import EnvWrapper
from codehack_baselines.envs.wrappers import ActionFrequency, CSVWriter, ValidAction


def make_env(env_name, task, config, *, csv_filename, render_mode=None):
    """Create a CodeHack environment instance.

    Args:
        env_name (str): The name of the environment to create.
        task (str): The specific task within the environment.
        config (dict): Configuration settings for the environment.
        render_mode (str, optional): Rendering mode for the environment. Defaults to None.

    Returns:
        EnvWrapper: A wrapped environment instance.

    Raises:
        ValueError: If the environment name is not recognized.
    """
    if env_name != "codehack":
        raise ValueError(f"Unknown environment: {env_name}. Only 'codehack' is supported.")

    from codehack_baselines.envs.codehack.codehack_env import make_codehack_env

    env = make_codehack_env(env_name, task, config, render_mode=render_mode)

    if config.envs.env_kwargs.record_videos:
        from codehack_baselines.envs.wrappers import Recorder

        env = Recorder(env, Path(config.exp_manager.output_dir) / env_name / task)

    env = EnvWrapper(env, env_name, task, instruction_prompt_kwargs=config.envs.instruction_prompt_kwargs)

    env = ActionFrequency(env)
    env = ValidAction(env)
    if csv_filename is not None:
        env = CSVWriter(env, task, csv_filename)

    return env
