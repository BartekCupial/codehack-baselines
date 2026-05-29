WIKI_TIPS = """
General Tips:
- Explore the environment to find the stairs down to the next level.
- NetHack rewards careful and methodical play. Take your time as rash decisions usually lead to an early death.
- Prioritize equipping reliable armor and weaponry, and upgrade as soon as better items become available.
- If you're weakened by hunger, pray for nutrition if your deity is receptive. Save permanent food (rations, tins, etc.) for emergencies when prayer isn't an option.
- By level 8 (typically XL 6-9) your gear should evolve from starting pieces to better loot found in the Mines. Your goal is AC -3 or better by the time you decide to venture lower into the dungeon.

Mines Specific Tips:
- Stairs to the mines lie on one of the dungeon levels 2-4.
- Avoid fighting too many monsters at once, escape upstairs or back off if not prepared.
- Kill dwarves to get a dwarvish mithril-coat.
- Don't dip items in fountains in mine town.
- Don't destroy walls in mine town.
- Don't kick doors in mine town.
- Don't attack peaceful monsters in mine town.
- Don't steal from shops.
"""

GAME_MECHANICS_TIPS = """
Game Mechanics Tips:
- You are the "@" symbol. Other "@" symbols may appear on the map. These are NPCs (humans, shopkeepers, guards, elves). Do not confuse them with yourself; read the message and cursor if necessary.
- When the message asks for a completion, such as: "What do you want to eat? [d or ?*]", you should respond with a single character corresponding to the item you want to eat/use.
    - For example, "What do you want to eat? [dgh or ?*]" -> Possible answers are "d", "g", or "h" to eat the associated food.
- When selecting multiple items (e.g., in a multi-pickup menu), after outputting the letters of the items you wish to select, you must output the action "more" to confirm the selection and close the menu.
- When the message asks for a direction, such as: "In what direction?" you should respond with a direction.
- When the message has --More-- at the end, your next action should be "more" to see the rest of the message.
- You can attack monsters by moving into them.
- If you are in a room without doors or corridor that seems like a dead end, use the 'search' command multiple times. Hidden doors and passages are common.
- Do not use the 'up' or 'upstairs' command on the first level (DLVL 1). Going up on the first level results in quitting the game and losing immediately. Only use 'down' to progress deeper.
"""
