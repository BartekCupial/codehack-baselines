from collections import namedtuple

import gymnasium as gym
from codehack.wrappers import CodeHackWrapper
from nle import nle_language_obsv

from codehack_baselines.envs.spaces import Strings

BLStats = namedtuple(
    "BLStats",
    "x y strength_percentage strength dexterity constitution intelligence wisdom charisma score hitpoints max_hitpoints depth gold energy max_energy armor_class monster_level experience_level experience_points time hunger_state carrying_capacity dungeon_number level_number prop_mask align_bits",
)


def is_wrapped(env, wrapper_class):
    current_env = env
    while hasattr(current_env, "env"):
        if isinstance(current_env, wrapper_class):
            return True
        current_env = current_env.env
    return isinstance(current_env, wrapper_class)


class LanguageWrapper(gym.Wrapper):
    def __init__(self, env, use_map_description: bool = False):
        super().__init__(env)

        self.use_map_description = use_map_description

        if not is_wrapped(self.env, CodeHackWrapper):
            raise ValueError("LanguageWrapper requires CodeHackWrapper as base.")

        self.action_str_desc_map = {}
        self.bot = self.env.bot

        # Iterate over ALL strategies (Code skills + Primitives)
        # The Bot.strategies dictionary is the single source of truth
        for name, strategy_fn in self.bot.strategies.items():

            # Action string for the LLM is the function name (e.g. "north", "open_doors")
            action_str = name

            # Description comes from the docstring
            if strategy_fn.__doc__:
                action_desc = strategy_fn.__doc__.strip().split("\n")[0].strip()
            else:
                action_desc = "perform action " + name

            self.action_str_desc_map[action_str] = action_desc

        self.nle_language = nle_language_obsv.NLELanguageObsv()
        self.language_action_space = self.create_action_space()
        self.done = False
        self.max_steps = self.env.unwrapped._max_episode_steps

    def pre_reset(self):
        pass

    def reset(self, **kwargs):
        self.pre_reset()
        self.obs, self.info = self.env.reset(**kwargs)

        return self.post_reset(self.obs), self.info

    def post_reset(self, nle_obs):
        return self.nle_process_obs(nle_obs)

    def pre_step(self, action):
        pass

    def step(self, action):
        self.pre_step(action)

        self.obs, reward, term, trun, self.info = self.env.step(action)

        return self.post_step(self.obs), reward, term, trun, self.info

    def post_step(self, nle_obs):
        return self.nle_process_obs(nle_obs)

    @property
    def default_action(self):
        if "esc" in self.action_str_desc_map:
            return "esc"
        elif "cancel" in self.action_str_desc_map:
            return "cancel"
        elif "north" in self.action_str_desc_map:
            return "north"
        else:
            raise ValueError("No default action found.")

    def get_text_action(self, action):
        return action

    def populate_obs(self, nle_obs):
        text_glyphs = self.nle_language.text_glyphs(nle_obs["glyphs"], nle_obs["blstats"]).decode("latin-1")
        blstats = BLStats(*nle_obs["blstats"])
        d_map = self.env.bot.current_level

        # Check for background object at player position
        bg_glyph = -1
        if 0 <= blstats.y < d_map.objects.shape[0] and 0 <= blstats.x < d_map.objects.shape[1]:
            bg_glyph = d_map.objects[blstats.y, blstats.x]

        if bg_glyph != -1:
            name = self.nle_language.lookup_glyph(bg_glyph)

            ignored_surfaces = {
                "room floor",
                "dark room floor",
                "corridor floor",
                "lit corridor floor",
                "dark area",
                "vertical wall",
                "horizontal wall",
            }

            if name and name not in ignored_surfaces:
                text_glyphs += f"\nYou are standing on {name}."

        return {
            **nle_obs,
            "text_glyphs": text_glyphs,
            "text_cursor": self.nle_language.text_cursor(
                nle_obs["glyphs"], nle_obs["blstats"], nle_obs["tty_cursor"]
            ).decode("latin-1"),
            "text_blstats": self.nle_language.text_blstats(nle_obs["blstats"]).decode("latin-1"),
            "text_inventory": self.env.bot.get_inventory_description(),
            "text_map": self.env.bot.get_map_description(),
        }

    def nle_process_obs(self, nle_obs):
        nle_obs = self.populate_obs(nle_obs)

        img = None
        text = self.render_hybrid(nle_obs)

        return {
            "text": text,
            "image": img,
            "obs": nle_obs,
        }

    def get_stats(self):
        return self.info.get("episode_extra_stats", {})

    def create_action_space(self):
        all_actions = list(self.action_str_desc_map.keys())
        return Strings(all_actions)

    def ascii_render(self, chars):
        rows, cols = chars.shape
        result = ""
        for i in range(rows):
            for j in range(cols):
                entry = chr(chars[i, j])
                result += entry
            result += "\n"
        return result

    def render_text(self, nle_obs):
        long_term_observations = [
            ("text_message", "message"),
            ("text_glyphs", "language observation"),
            ("text_cursor", "cursor"),
        ]

        short_term_observations = []

        if self.use_map_description:
            short_term_observations.append(("text_map", "map description"))

        short_term_observations += [
            ("text_blstats", "statistics"),
            ("text_inventory", "inventory"),
        ]

        long_term_context = "\n".join([f"{name}:\n{nle_obs[key]}\n" for key, name in long_term_observations])
        short_term_context = "\n".join([f"{name}:\n{nle_obs[key]}\n" for key, name in short_term_observations])

        return {
            "long_term_context": long_term_context,
            "short_term_context": short_term_context,
        }

    def render_hybrid(self, nle_obs):
        ascii_map = self.ascii_render(nle_obs["tty_chars"])
        cursor = nle_obs["tty_cursor"]
        cursor = f"(x={cursor[1]}, y={cursor[0]})"
        ascii_map = "\n".join(ascii_map.split("\n")[1:])  # remove first line

        nle_obs["map"] = ascii_map
        nle_obs["text_cursor"] = nle_obs["text_cursor"] + "\n" + cursor

        long_term_observations = [
            ("text_message", "message"),
            ("text_glyphs", "language observation"),
            ("text_cursor", "cursor"),
        ]

        short_term_observations = []

        if self.use_map_description:
            short_term_observations.append(("text_map", "map description"))

        short_term_observations += [
            ("map", "map"),
            ("text_inventory", "inventory"),
        ]

        long_term_context = "\n".join([f"{name}:\n{nle_obs[key]}\n" for key, name in long_term_observations])
        short_term_context = "\n".join([f"{name}:\n{nle_obs[key]}\n" for key, name in short_term_observations])

        return {
            "long_term_context": long_term_context,
            "short_term_context": short_term_context,
        }
