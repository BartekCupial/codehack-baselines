import re
import xml.dom.minidom
from collections import deque
from typing import Any, Dict, List, Optional

from codehack.utils.utils import get_function_by_name
from vllm import SamplingParams

from codehack_baselines.agents.base import BaseAgent
from codehack_baselines.envs.codehack.actions import NLE_DESCRIPTIONS
from codehack_baselines.envs.codehack.instruction_prompt import format_actions_list, get_task_goal, get_task_primitives
from codehack_baselines.envs.codehack.tips import GAME_MECHANICS_TIPS, WIKI_TIPS
from codehack_baselines.utils.message_log import compress_message_text  # noqa: F401


class TagBuilder:
    """Parametrized tag helper to keep prompts parseable."""

    @staticmethod
    def tag(name: str, content: Any, indent: bool = False) -> str:
        content_str = str(content).strip()
        tagged = f"<{name}>\n{content_str}\n</{name}>"
        if indent:
            try:
                dom = xml.dom.minidom.parseString(tagged)
                return dom.toprettyxml(indent="    ")
            except Exception:
                return tagged
        return tagged


def ascii_render(chars, include_char_xml_tags: bool = True) -> str:
    rows, cols = chars.shape
    result = []
    for i in range(rows):
        result_row = ""
        for j in range(cols):
            if include_char_xml_tags:
                entry = "<" + chr(chars[i, j]) + ">"
            else:
                entry = chr(chars[i, j])
            result_row += entry
        result.append(result_row)
    return "\n".join(result)


def map_render(chars, include_char_xml_tags: bool = True) -> str:
    ascii_map = ascii_render(chars, include_char_xml_tags)
    lines = ascii_map.split("\n")
    ascii_map = "\n".join([""] + lines[1:-2])

    return ascii_map


def build_actor_system_prompt(
    task_goal: str, commands_list: Optional[str] = None, tools_list: Optional[str] = None
) -> str:
    persona = f"You are an expert NetHack player. Your task is to: {task_goal}"

    command = ["command"] if commands_list else []
    tool = ["tool"] if tools_list else []
    command_or_tool = " or ".join([a for a in command + tool])

    instructions = [
        "Analyze the observation.",
        f"Choose the best immediate action from the {command_or_tool} list.",
        "Provide ONLY the action command inside <action> tags.",
    ]

    # Use appropriate examples based on whether we're using tools (strategies) or commands (primitives)
    if tools_list and commands_list:
        examples = "'explore', 'open_doors', 'north'"
    elif tools_list:
        examples = "'explore', 'open_doors', 'pickup_coin'"
    else:
        examples = "'north', 'fight', 'search'"

    prompt = [
        persona,
        TagBuilder.tag("task_instruction", "\n".join(f"- {i}" for i in instructions)),
        TagBuilder.tag("tips", f"{WIKI_TIPS}\n{GAME_MECHANICS_TIPS}"),
        TagBuilder.tag(
            "output_format",
            TagBuilder.tag("action", f"(The immediate {command_or_tool} to execute, e.g., {examples})"),
        ),
    ]

    if commands_list:
        prompt.insert(3, TagBuilder.tag("commands", commands_list))

    if tools_list:
        prompt.insert(3, TagBuilder.tag("tools", tools_list))

    return "\n\n".join(prompt)


def build_observation_block(
    obs_history: List[Dict[str, Any]], include_map: bool, include_char_xml_tags: bool = True
) -> str:
    last_obs = obs_history[-1]["obs"]

    # Message log from history
    messages = [compress_message_text(obs["obs"]["text_message"]) for obs in obs_history]

    components = [
        TagBuilder.tag("message_log", "\n".join(messages)),
        TagBuilder.tag("cursor", last_obs["text_cursor"]),
        TagBuilder.tag("map description", last_obs["text_map"]),
        TagBuilder.tag("stats", last_obs["text_blstats"]),
        TagBuilder.tag("language_observation", last_obs["text_glyphs"]),
        TagBuilder.tag("inventory", last_obs["text_inventory"]),
    ]

    if include_map:
        map_ascii = map_render(last_obs["tty_chars"], include_char_xml_tags)
        components.insert(4, TagBuilder.tag("map", map_ascii))

    return TagBuilder.tag("current_state", "\n".join(components))


def build_recent_conversation_messages(
    obs_history: List[Dict[str, Any]],
    act_history: List[str],
    include_map: bool,
    include_char_xml_tags: bool = True,
    num_observations: int = 2,
) -> List[Dict[str, Any]]:
    messages = []

    for idx in range(min(num_observations, len(obs_history))):
        obs_end = max(1, len(obs_history) - num_observations + idx + 1)
        act_end = max(0, len(act_history) - num_observations + idx + 1)

        current_obs_history = obs_history[:obs_end]
        current_act_history = act_history[:act_end]

        if current_act_history and idx > 0:
            assistant_response = TagBuilder.tag("action", current_act_history[-1])
            messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_response}]})

        blocks = [
            build_actions_history_block(current_act_history),
            build_observation_block(current_obs_history, include_map, include_char_xml_tags),
            build_feedback_block(current_obs_history),
        ]
        actor_user = "\n\n".join(filter(None, blocks))
        messages.append({"role": "user", "content": [{"type": "text", "text": actor_user}]})

    return messages


def build_actions_history_block(act_history: List[str]) -> str:
    return TagBuilder.tag("action_history", "\n".join(act_history))


def build_feedback_block(obs_history: List[Dict[str, Any]]) -> str:
    feedback = obs_history[-1]["obs"].get("text_feedback", "")

    if feedback != "":
        return TagBuilder.tag("feedback", feedback)

    else:
        return None


class CodeHackAgent(BaseAgent):
    def __init__(self, llm_backend, prompt_builder, config):
        super().__init__(llm_backend, prompt_builder)

        self.act_sampling_params = SamplingParams(**config.agent.actor.sampling_params)
        self.config = config
        codehack_kwargs = self.config.envs.codehack_kwargs

        # NOTE: this is a hack
        env_name = self.config.envs.train_env_names
        tasks = self.config.tasks.codehack_tasks
        self.task = tasks[0]
        assert env_name == "codehack", "CodeHackAgent only supports CodeHack environment."
        assert len(tasks) == 1, "CodeHackAgent only supports single task training."

        # build the commands and tools list
        if codehack_kwargs.primitives:
            actions = get_task_primitives(self.task)
            descriptions = [NLE_DESCRIPTIONS[action] for action in actions]
            self.commands_list = format_actions_list(actions, descriptions)
        else:
            self.commands_list = None

        strategies = []
        for strategy_name in codehack_kwargs.strategies:
            strategy_func = get_function_by_name(codehack_kwargs.strategies_loc, strategy_name)
            strategies.append(strategy_func)

        if len(strategies) != 0:
            actions = []
            descriptions = []
            for strategy_fn in strategies:
                name = strategy_fn.__name__
                doc = strategy_fn.__doc__.strip().split("\n")[0].strip()
                assert doc, f"Strategy {name} is missing a docstring description."
                actions.append(name)
                descriptions.append(doc)

            self.tools_list = format_actions_list(actions, descriptions)
        else:
            self.tools_list = None

        self.max_history = self.config.agent.max_history
        self.obs_history = deque(maxlen=self.max_history)
        self.act_history = deque(maxlen=self.max_history)

    def reset(self):
        self.obs_history.clear()
        self.act_history.clear()

        self.task_goal = get_task_goal(self.task)

    async def generate(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        output, action_token_ids, prompt_token_ids, logprob, input_prompt, total_num_output_tokens = (
            await self.llm_backend.chat(conversation=messages, sampling_params=self.act_sampling_params)
        )

        return {
            "text": output,
            "action_token_ids": action_token_ids,
            "prompt_token_ids": prompt_token_ids,
            "logprobs": logprob,
            "input_prompt": input_prompt,
            "total_num_output_tokens": total_num_output_tokens,
        }

    async def act(self, obs, prev_action=None):
        self.obs_history.append(obs)

        actor_sys = build_actor_system_prompt(self.task_goal, self.commands_list, self.tools_list)
        actor_messages = [
            {"role": "system", "content": [{"type": "text", "text": actor_sys}]},
            *build_recent_conversation_messages(
                list(self.obs_history),
                list(self.act_history),
                include_map=True,
                include_char_xml_tags=self.config.envs.codehack_kwargs.use_char_xml_tags,
                num_observations=self.config.envs.codehack_kwargs.num_recent_observations,
            ),
        ]

        actor_res = await self.generate(actor_messages)
        parsed_action = self.parse_tag_content(actor_res["text"], ["action"])[0] or "noop"
        text_without_thinking = self.remove_thinking_tokens(actor_res["text"])

        self.act_history.append(parsed_action)

        return (
            actor_res["text"],
            text_without_thinking,
            parsed_action,
            actor_res["action_token_ids"],
            actor_res["prompt_token_ids"],
            actor_res["logprobs"],
            actor_res["input_prompt"],
            actor_res["total_num_output_tokens"],
        )

    def parse_tag_content(self, text: str, tags: List[str]) -> List[str]:
        """Consistency: Generic parser for any tag list."""
        results = []
        for tag in tags:
            match = re.search(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
            results.append(match.group(1).strip() if match else "")
        return results

    def remove_thinking_tokens(self, text: str) -> str:
        """
        Remove everything outside of <action> tags, but include the <action> tags.
        """
        match = re.search("<action>(.*?)</action>", text, re.DOTALL | re.IGNORECASE)
        return f"<action>\n{match.group(1).strip()}\n</action>" if match else "<action>\nnoop\n</action>"
