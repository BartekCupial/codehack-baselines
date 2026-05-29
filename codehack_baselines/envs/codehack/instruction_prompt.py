from typing import List

from .actions import MINIHACK_ACTIONS, NLE_ACTIONS


def format_actions_list(actions: List[str], descriptions: List[str]):
    """
    Groups actions to save tokens. Detailed descriptions for commands,
    but summarized for menu/character keys.
    """
    command_entries = []
    has_menu_keys = False

    for action, desc in zip(actions, descriptions):
        # Multi-character actions are primary commands (e.g., 'north', 'eat')
        # Single digits '0'-'9' are often used in menus too.
        if len(action) > 1:
            command_entries.append(f"{action}: {desc}")
        else:
            has_menu_keys = True

    action_strings = "\n".join(command_entries)

    if has_menu_keys:
        action_strings += "\n\n**Menu & Prompt Keys:**\n"
        action_strings += "Any single character (a-z, A-Z) or digit (0-9) is a valid action when responding to game prompts or selecting items from menus."

    return action_strings


def get_task_primitives(task: str) -> List[str]:
    if "minihack" in task.lower():
        actions = MINIHACK_ACTIONS

        return actions
    elif "nethack" in task.lower():
        actions = NLE_ACTIONS

        return actions
    else:
        raise ValueError(f"Unknown NLE task: {task}")


def get_task_goal(task: str) -> str:
    if "MiniHack" in task:
        if "Corridor" in task:
            goal = "You need to explore the level and reach the stairs down."
        elif "Quest-Easy" in task:
            goal = "You need to make use of an object is laying around for crossing a lava river (this can be any object allowing levitation or freezing), fight the monsters and reach the stairs down."
        elif "Quest-Medium" in task:
            goal = "You need to pickup the item for later, then fight the monsters in the corridor to avoid being surrounded, finally use the item to cross lava river (this can be any object allowing levitation or freezing) and reach the stairs down."
        elif "Quest-Hard" in task:
            goal = "You need navigate the maze to find the exit ending with door, then pickup items, use the items to cross lava river (this can be any object allowing levitation or freezing). Then use the wand of death to kill the deadly monster guarding the stairs down."
        elif "Boxoban" in task:
            goal = "You are playing Boxoban, a box-pushing game inspired by Sokoban. You need to push the boulders onto the fountains on the map. You can push the boulders by walking into them, as long as there are no obstacles behind them."
        elif "WoD" in task:
            goal = "You need to make use of wand of death to kill a deadly monster guarding the stairs down."
        else:
            goal = "You need to get as far as possible in the game."

    elif "NetHack" in task:
        goal = "You need to get as far as possible in the game."

    else:
        raise ValueError(f"Unknown NLE task: {task}")

    return goal
