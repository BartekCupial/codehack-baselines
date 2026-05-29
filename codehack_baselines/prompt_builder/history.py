import base64
from collections import deque
from io import BytesIO
from typing import List, Optional


def _process_image_openai(image):
    """Process an image for OpenAI API by converting it to base64."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}


class HistoryPromptBuilder:
    """
    Builds a prompt with a history of observations and actions.
    """

    def __init__(
        self,
        max_history: int = 16,
        max_image_history: int = 1,
        system_prompt: Optional[str] = None,
        max_cot_history: int = 1,
    ):
        self.max_history = max_history
        self.max_image_history = min(max_image_history, max_history)
        self.max_cot_history = max_cot_history

        self._events = deque(maxlen=max_history)

        self.system_prompt = system_prompt

    def update_instruction_prompt(self, instruction: str):
        """Set the system-level instruction prompt."""
        self.system_prompt = instruction

    def update_observation(self, obs: dict):
        """
        Add an observation as a new round. Each time we get an observation,
        we create a new round (a new list in the deque).
        """
        self._events.append([])

        long_term_context = obs["text"].get("long_term_context", "")
        short_term_context = obs["text"].get("short_term_context", "")
        image = obs.get("image", None)

        self._events[-1].append(
            {
                "type": "observation",
                "text": long_term_context,
                "short_term": short_term_context,
                "image": image,
            }
        )

    def update_action(self, action: str):
        """
        Add an action to the current round.
        """
        if not action:
            return
        if not self._events:
            self._events.append([])

        self._events[-1].append(
            {
                "type": "action",
                "action": action,
            }
        )

    def pop_obs(self):
        if self._events:
            self._events.pop()

    def pop_action(self):
        if self._events:
            self._events[-1].pop()

    def reset(self):
        """Clear the event history."""
        self._events.clear()

    def get_prompt(self) -> List[dict]:
        """
        Generate a list of chat messages (OpenAI-style).
        """
        messages = []

        # 1) System prompt
        if self.system_prompt:
            messages.append({"role": "user", "content": [{"type": "text", "text": self.system_prompt}]})

        images_included = 0

        # Helper function to append text (and optional image) to the last user message
        def append_to_user_message(text: str, image=None):
            nonlocal messages, images_included

            # If there's a user message at the end, append there
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].append({"type": "text", "text": text})
                if image is not None and images_included < self.max_image_history:
                    messages[-1]["content"].append(_process_image_openai(image))
                    images_included += 1
            else:
                new_content = [{"type": "text", "text": text}]
                if image is not None and images_included < self.max_image_history:
                    new_content.append(_process_image_openai(image))
                    images_included += 1

                messages.append({"role": "user", "content": new_content})

        # 2) Unroll each sub-event in each round:
        for idx, round_events in enumerate(self._events):
            for event in round_events:
                etype = event["type"]

                if etype == "observation":
                    # Construct text for observation
                    short_term_txt = event.get("short_term", "")
                    text_str = ""
                    if short_term_txt and idx == len(self._events) - 1:
                        text_str += f"Current Observation:\n{short_term_txt}\n" + event["text"] + "\n"
                    else:
                        text_str += "Observation:\n" + event["text"] + "\n"

                    img = event.get("image", None)
                    append_to_user_message(text_str, img)

                elif etype == "action":
                    messages.append({"role": "assistant", "content": [{"type": "text", "text": event["action"]}]})

        return messages
