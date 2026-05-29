from codehack_baselines.prompt_builder.nethack_prompt_aug import GAME_MECHANICS_TIPS, WIKI_TIPS


def get_instruction_prompt(env, task=None, use_wiki_tips: bool = False, use_game_mechanics_tips: bool = False):
    action_strings = ",\n".join(f"{action}: {description}" for action, description in env.action_str_desc_map.items())
    instruction_prompt = f"""
You are an agent playing NetHack. The following are the possible actions you can take in the game, followed by a short description of each action:

{action_strings}.

{WIKI_TIPS if use_wiki_tips else ""}

{GAME_MECHANICS_TIPS if use_game_mechanics_tips else ""}

In a moment I will present a history of actions and observations from the game.
Your goal is to get as far as possible in the game.

PLAY!
""".strip()

    # print(instruction_prompt)

    return instruction_prompt
