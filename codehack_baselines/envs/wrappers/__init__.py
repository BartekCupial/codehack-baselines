from codehack_baselines.envs.wrappers.action_frequency import ActionFrequency
from codehack_baselines.envs.wrappers.csv_writer import CSVWriter
from codehack_baselines.envs.wrappers.gym_compatibility import GymV21CompatibilityV0
from codehack_baselines.envs.wrappers.language_wrapper import LanguageWrapper
from codehack_baselines.envs.wrappers.valid_action import ValidAction

__all__ = [
    "CSVWriter",
    "ValidAction",
    "ActionFrequency",
    "GymV21CompatibilityV0",
    "LanguageWrapper",
    "Recorder",
    "NLEImageTTYRender",
]


def __getattr__(name):
    if name == "Recorder":
        from codehack_baselines.envs.wrappers.recorder import Recorder

        return Recorder

    if name == "NLEImageTTYRender":
        from codehack_baselines.envs.wrappers.tty_render import NLEImageTTYRender

        return NLEImageTTYRender

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
