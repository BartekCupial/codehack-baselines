import logging
import uuid
from typing import Dict, List, Optional

import ray
import vllm
from packaging.version import Version
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.lora.request import LoRARequest

log = logging.getLogger(__name__)


@ray.remote
class VLLMEngineActor:
    async def __init__(self, config):
        logging.basicConfig(
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.INFO,
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.config = config
        self.engine = AsyncLLMEngine.from_engine_args(
            AsyncEngineArgs(
                model=config.vllm.pretrain,
                revision=config.vllm.revision,
                trust_remote_code=True,
                tensor_parallel_size=config.vllm.tensor_parallel_size,
                pipeline_parallel_size=config.vllm.pipeline_parallel_size,
                dtype=config.vllm.dtype,
                seed=config.vllm.seed,
                enable_prefix_caching=config.vllm.enable_prefix_caching,
                max_model_len=config.vllm.max_model_len,
                gpu_memory_utilization=config.vllm.gpu_memory_utilization,
                enforce_eager=config.vllm.enforce_eager,
                kv_cache_dtype=config.vllm.kv_cache_dtype,
                enable_lora=config.lora.enabled,
                max_lora_rank=config.lora.policy.r,
            )
        )

        log.info("Async LLM Engine initialized.")

        self.active_lora_path: Optional[str] = None
        self.lora_version: int = 0

        # vLLM V1: get_tokenizer is an async method
        if Version(vllm.__version__) >= Version("0.12.0"):
            self.tokenizer = self.engine.get_tokenizer()
        else:
            self.tokenizer = await self.engine.get_tokenizer()

        log.info("Tokenizer initialized.")

    def update_lora(self, lora_path: str) -> bool:
        """
        Updates the active LoRA adapter.
        vLLM loads this on-the-fly during the next request.
        """
        log.info(f"Switching vLLM to adapter: {lora_path}")
        self.active_lora_path = lora_path
        self.lora_version += 1
        return True

    def ready(self):
        """
        Simple ping to verify actor is initialized.
        """
        return True

    def get_tokenizer(self):
        """
        Returns the tokenizer instance.
        """
        return self.tokenizer

    async def _process_request(self, messages: List[Dict[str, str]], sampling_params: SamplingParams) -> dict:
        try:
            prompt_msgs = []
            for m in messages:
                # Flatten OpenAI content types into plain string
                content = ""
                for c in m["content"]:
                    # Only support text for now; extend if you want image input etc.
                    if c["type"] == "text":
                        content += c.get("text", "")
                prompt_msgs.append({"role": m["role"], "content": content})

            prompt = self.tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, **self.config.vllm.chat_template_kwargs
            )

            # Each request needs a unique ID
            request_id = str(uuid.uuid4())

            lora_request = None
            if self.active_lora_path is not None:
                lora_request = LoRARequest(
                    f"sft_adapter_v{self.lora_version}",
                    self.lora_version,
                    self.active_lora_path,
                )

            results_generator = self.engine.generate(
                prompt,
                sampling_params,
                request_id,
                lora_request=lora_request,
            )

            # The generation is asynchronous and streaming. We iterate to get the final result.
            final_output = None
            async for request_output in results_generator:
                final_output = request_output

            if final_output and final_output.outputs:
                prompt_token_ids = final_output.prompt_token_ids
                action = final_output.outputs[0].text
                action_token_ids = final_output.outputs[0].token_ids
                logprobs = final_output.outputs[0].cumulative_logprob

                return {
                    "action": action,
                    "logprobs": logprobs,
                    "action_token_ids": action_token_ids,
                    "prompt_token_ids": prompt_token_ids,
                    "input_prompt": prompt_msgs,
                    "total_num_output_tokens": len(action_token_ids),
                }

            if final_output is None:
                log.warning("vLLM request ended with final_output=None")
            elif not final_output.outputs:
                log.warning("vLLM request ended with no outputs: %r", final_output)

            return {
                "action": "",
                "logprobs": None,
                "action_token_ids": None,
                "prompt_token_ids": None,
                "input_prompt": None,
                "total_num_output_tokens": 0,
            }

        except Exception as e:
            log.exception(f"Error processing request: {e}")
            return {
                "action": "",
                "logprobs": None,
                "action_token_ids": None,
                "prompt_token_ids": None,
                "input_prompt": None,
                "total_num_output_tokens": 0,
            }

    async def chat(self, messages: List[Dict[str, str]], sampling_params: SamplingParams) -> dict:
        return await self._process_request(messages, sampling_params)
