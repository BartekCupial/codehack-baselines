import logging
from types import SimpleNamespace

import ray
from transformers import AutoTokenizer
from vllm import SamplingParams

from codehack_baselines.inference.api_clients import LLMResponse, create_llm_client

log = logging.getLogger(__name__)


class LLMBackend:
    """
    A unified interface for interacting with either a vLLM engine
    or an external API client (OpenAI, Gemini, Claude).

    Decides which backend to use based on configuration and provides consistent
    methods for generation, tokenizer access, and shutdown.
    """

    def __init__(self, config):
        """
        Initializes the LLM backend.

        Args:
            config: The main configuration object. Expected to have:
                    - config.inference.use_vllm (bool): Determines the backend.
                    - config.vllm: Configuration for the vLLM engine if use_vllm is True.
                    - config.client: Configuration for the API client if use_vllm is False.
        """
        self.config = config

        if not hasattr(config, "inference") or not hasattr(config.inference, "use_vllm"):
            raise ValueError("Configuration must have an 'inference' section with 'use_vllm' flag.")

        self.use_vllm = config.inference.use_vllm

        if self.use_vllm:
            from codehack_baselines.inference.vllm_engine import VLLMEngineActor

            log.info("Initializing LLMBackend with vLLM.")
            num_gpus = config.vllm.tensor_parallel_size * config.vllm.pipeline_parallel_size
            self.backend = VLLMEngineActor.options(num_gpus=num_gpus).remote(config)
            ray.get(self.backend.ready.remote())
            self.tokenizer = ray.get(self.backend.get_tokenizer.remote())
            self.is_vllm = True
        else:

            client_config = {
                "client_name": config.inference.client.client_name,
                "model_id": config.inference.client.model_id,
                "base_url": config.inference.client.base_url,
                "generate_kwargs": {
                    "temperature": config.agent.actor.sampling_params.temperature,
                    "top_p": config.agent.actor.sampling_params.top_p,
                    "max_tokens": config.agent.actor.sampling_params.max_tokens,
                },
                "timeout": config.inference.client.timeout,
                "max_retries": config.inference.client.max_retries,
                "delay": config.inference.client.delay,
                "alternate_roles": config.inference.client.alternate_roles,
            }

            # Convert dict to an object with attributes for compatibility with create_llm_client
            client_config_obj = SimpleNamespace(**client_config)

            client_factory = create_llm_client(client_config_obj)
            self.backend = client_factory()
            self.is_vllm = False
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.vllm.pretrain,
                use_fast=False,
            )

        log.info("LLMBackend initialized successfully.")

    async def chat(self, conversation: list, sampling_params: SamplingParams = None):
        """
        Generates a response using the configured backend.

        Args:
            conversation (list): A list of message objects/dictionaries compatible with the backend.
                             For vLLM, this assumes the chat endpoint is used.
                             For API clients, this is passed directly.
            sampling_params (SamplingParams, optional): vLLM SamplingParams object.
                                                      Ignored if using an API client.

        Returns:
            tuple: A tuple containing (action, action_token_ids, prompt_token_ids, logprob).
                   - action (str): The generated text completion.
                   - action_token_ids (list[int] | None): Output token IDs (only from vLLM).
                   - prompt_token_ids (list[int] | None): Input token IDs (only from vLLM).
                   - logprob (float | None): Cumulative log probability (only from vLLM).
        """
        if self.is_vllm:
            if not sampling_params:
                sampling_params = SamplingParams(temperature=0.7, top_p=1.0, max_tokens=512)
            result = await self.backend.chat.remote(messages=conversation, sampling_params=sampling_params)
            return (
                result["action"],
                result["action_token_ids"],
                result["prompt_token_ids"],
                result["logprobs"],
                result["input_prompt"],
                result["total_num_output_tokens"],
            )

        else:
            # Convert the API format to the format expected by the client wrappers.
            formatted_conversation = []
            for msg in conversation:
                for content in msg["content"]:
                    formatted_conversation.append(
                        SimpleNamespace(role=msg["role"], content=content["text"], attachment=None)
                    )
            llm_response: LLMResponse = self.backend.generate(formatted_conversation)
            action = llm_response.completion

            logprob = None
            action_token_ids = self.tokenizer.encode(action, return_tensors="pt").tolist()[0]
            prompt_token_ids = []
            for msg in conversation:
                for content in msg["content"]:
                    prompt_token_ids.extend(self.tokenizer.encode(content["text"], return_tensors="pt").tolist()[0])

            return action, action_token_ids, prompt_token_ids, logprob, conversation, llm_response.output_tokens

    def get_tokenizer(self):
        """
        Returns the tokenizer instance if using VLLM, otherwise None.
        """
        # if self.is_vllm:
        #     return self.backend.tokenizer
        # else:
        #     # Close-source models don't expose their tokenizers
        #     return None

        return self.tokenizer

    def update_lora(self, lora_path: str):
        """
        Updates the LoRA weights of the underlying backend.
        """
        if self.is_vllm:
            ray.get(self.backend.update_lora.remote(lora_path))
        else:
            raise ValueError("Update LoRA weights is not supported for API clients.")

    def shutdown(self):
        """
        Calls the shutdown method of the underlying backend.
        """
        backend_name = "vLLM" if self.is_vllm else "API client"
        log.info("Shutting down LLMBackend backend (%s)...", backend_name)
        if hasattr(self.backend, "shutdown") and callable(self.backend.shutdown):
            self.backend.shutdown()
        else:
            log.info("Backend has no specific shutdown method.")
        log.info("LLMBackend shutdown complete.")
