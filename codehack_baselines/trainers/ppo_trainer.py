import copyreg
import gc
import importlib
import logging
import math
import os
import sys
from copy import deepcopy

import deepspeed
import numpy as np
import ray
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from deepspeed import TORCH_DISTRIBUTED_DEFAULT_PORT
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    TopPLogitsWarper,
    get_scheduler,
)
from transformers.integrations import HfDeepSpeedConfig

from codehack_baselines.utils.deepspeed import get_train_ds_config
from codehack_baselines.utils.logging import print_rich_single_line_metrics
from codehack_baselines.utils.ray import RayProcess
from codehack_baselines.utils.running_mean_std import RunningMeanStdInPlace
from codehack_baselines.utils.timing import Timing
from codehack_baselines.utils.training import (
    disable_dropout_in_model,
    first_true_indices,
    masked_whiten,
    truncate_response,
)

INVALID_LOGPROB = 0.0  # 1.0 in RLVR

log = logging.getLogger(__name__)


def _reduce_torch_config_module(obj):
    return importlib.import_module, (obj.__name__,)


def _register_torch_config_module_reducers():
    """Make PyTorch config modules serializable when Ray exports actor classes."""
    for module in list(sys.modules.values()):
        if type(module).__name__ == "ConfigModuleInstance":
            copyreg.pickle(type(module), _reduce_torch_config_module)


_register_torch_config_module_reducers()


def _get_lora_target_modules(target_modules):
    if isinstance(target_modules, str):
        return target_modules
    return list(target_modules)


def _model_needs_text_token_type_ids(model) -> bool:
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", "")
    return str(model_type).startswith("gemma3")


def _text_token_type_kwargs(model, input_ids):
    if _model_needs_text_token_type_ids(model):
        return {"token_type_ids": torch.zeros_like(input_ids)}
    return {}


@ray.remote(num_gpus=1)
class PPOTrainer(RayProcess):
    """
    A PPO-style trainer using DeepSpeed for distributed, memory-efficient training,
    with optional KL penalty against a reference policy, and with an added value model + GAE.
    """

    def __init__(
        self,
        world_size,
        rank,
        local_rank,
        master_addr,
        master_port,
        config,
        total_grad_steps=None,
    ):
        """
        PPO Trainer initialization.
        """
        RayProcess.__init__(self, world_size, rank, local_rank, master_addr, master_port)

        policy_id = f"{master_addr}_{master_port}_{world_size}_{rank}_{local_rank}"
        self.timing = Timing(name=f"PPO Trainer {policy_id} profile")

        self.config = config
        self.total_grad_steps = total_grad_steps

        self.config.train.mini_batch_size = int(config.train.local_mini_batch_size * self.world_size)

        # add custom padding token to tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.model.agent_model_id, padding_side="right")

        if "llama" in config.model.agent_model_id.lower():
            self.tokenizer.pad_token_id = 128002  # <|reserved_special_token_0|>
        elif self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # set stop_token_id on config
        if self.config.generation_config.stop_token == "eos":
            self.config.generation_config.stop_token_id = self.tokenizer.eos_token_id
        elif self.config.generation_config.stop_token == "period":
            self.config.generation_config.stop_token_id = self.tokenizer.encode(".")[0]

        # some completions end in <|eom_id|> rather than <|eot_id|>
        if (
            self.config.generation_config.eom_token_id is not None
            and self.config.generation_config.eom_token_id in self.tokenizer.vocab
        ):
            self.config.generation_config.eom_token_id = self.tokenizer.vocab[
                self.config.generation_config.eom_token_id
            ]

        self.deepspeed_stage = config.train.deepspeed_stage

        self.global_step = 0
        self.grad_step = 0

        self.top_p_logits_warper = TopPLogitsWarper(top_p=self.config.agent.actor.sampling_params.top_p)
        self.shared_policy_value_model = (
            config.train.shared_policy_value_model
            and bool(self.config.lora.enabled)
            and self.config.model.agent_model_id == self.config.model.reward_model_id
        )

    def _set_policy_adapter_if_shared(self) -> None:
        if self.shared_policy_value_model:
            self.policy_engine.module.set_adapter("policy_adapter")

    def _set_value_adapter_if_shared(self) -> None:
        if self.shared_policy_value_model:
            self.policy_engine.module.set_adapter("value_adapter")

    def _shared_adapter_grad_norm(self, adapter_tokens: tuple[str, ...]) -> float:
        """
        Compute distributed L2 grad norm for selected adapter parameters in shared mode.
        """
        grad_norm_sq = torch.zeros(1, device=self.policy_engine.device, dtype=torch.float32)
        try:
            # ZeRO-3 often keeps grads partitioned/off-param, so `param.grad` can be None.
            from deepspeed.utils import safe_get_full_grad
        except Exception:
            safe_get_full_grad = None

        for name, param in self.policy_engine.module.named_parameters():
            if not any(token in name for token in adapter_tokens):
                continue

            grad = None
            if safe_get_full_grad is not None:
                try:
                    grad = safe_get_full_grad(param)
                except Exception:
                    grad = None

            if grad is None:
                grad = param.grad

            if grad is not None:
                grad = grad.detach().float()
                if grad.device != grad_norm_sq.device:
                    grad = grad.to(grad_norm_sq.device)
                grad_norm_sq += torch.sum(grad * grad)

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(grad_norm_sq, op=dist.ReduceOp.SUM)
        return torch.sqrt(grad_norm_sq).item()

    def from_pretrained(self):
        # ===========================================
        # LoRA mode, using single model with policy + value adapters
        # ===========================================
        ds_config = get_train_ds_config(self.config)
        ds_init_config = ds_config
        if ds_config is not None and self.shared_policy_value_model:
            base_clip = float(ds_config.get("gradient_clipping", 0.0) or 0.0)
            if base_clip > 0.0:
                ds_init_config = deepcopy(ds_config)
                ds_init_config["gradient_clipping"] = base_clip * math.sqrt(2.0)

        if ds_init_config is not None and ds_init_config["zero_optimization"]["stage"] == 3:
            dschf = HfDeepSpeedConfig(ds_init_config)
        else:
            dschf = None
        log.info(f"{dschf=}")

        gc.collect()
        torch.cuda.empty_cache()

        # -------------------------
        # 1. Load base reference
        # -------------------------
        policy_model = AutoModelForCausalLM.from_pretrained(
            self.config.model.agent_model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        policy_model.config.use_cache = False
        policy_model = disable_dropout_in_model(policy_model)
        if self.shared_policy_value_model:
            policy_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            policy_model.enable_input_require_grads()
        else:
            policy_model.gradient_checkpointing_enable()

        for name, param in policy_model.named_parameters():
            param.requires_grad = False

        # -------------------------
        # 2. POLICY
        # -------------------------
        self.policy_lora_config = LoraConfig(
            r=self.config.lora.policy.r,
            lora_alpha=self.config.lora.policy.alpha,
            lora_dropout=self.config.lora.policy.dropout,
            bias="none",
            task_type=self.config.lora.policy.task_type,
            target_modules=_get_lora_target_modules(self.config.lora.policy.target_modules),
            use_rslora=self.config.lora.rslora,
        )

        policy_model = get_peft_model(policy_model, self.policy_lora_config, adapter_name="policy_adapter")
        policy_model.set_adapter("policy_adapter")

        if self.shared_policy_value_model:
            log.info("Policy and value model IDs match: using one shared base model with two LoRA adapters.")
            shared_value_task_type = self.config.lora.policy.task_type

            self.value_lora_config = LoraConfig(
                r=self.config.lora.value.r,
                lora_alpha=self.config.lora.value.alpha,
                lora_dropout=self.config.lora.value.dropout,
                bias="none",
                task_type=shared_value_task_type,
                target_modules=_get_lora_target_modules(self.config.lora.value.target_modules),
                use_rslora=self.config.lora.rslora,
            )
            policy_model.add_adapter("value_adapter", self.value_lora_config)
            hidden_size = getattr(policy_model.config, "hidden_size", None)
            if hidden_size is None and hasattr(policy_model.config, "text_config"):
                hidden_size = getattr(policy_model.config.text_config, "hidden_size", None)
            if hidden_size is None:
                raise AttributeError(
                    f"Could not determine hidden_size for config type {type(policy_model.config).__name__}"
                )
            policy_model.value_head = nn.Linear(hidden_size, 1, bias=False, dtype=torch.bfloat16)

            for _, param in policy_model.named_parameters():
                param.requires_grad = False

            policy_params = []
            value_params = []
            for name, param in policy_model.named_parameters():
                if "policy_adapter" in name:
                    param.requires_grad = True
                    policy_params.append(param)
                elif "value_adapter" in name or "value_head" in name:
                    param.requires_grad = True
                    value_params.append(param)

            optimizer_groups = [
                {"params": policy_params, "lr": self.config.train.policy.lr},
                {"params": value_params, "lr": self.config.train.value.lr},
            ]
            if self.config.train.offload_optimizer:
                from deepspeed.ops.adam import DeepSpeedCPUAdam

                self.policy_optimizer = DeepSpeedCPUAdam(optimizer_groups)
            else:
                self.policy_optimizer = torch.optim.AdamW(optimizer_groups)

            warm_up_steps = self.config.train.policy.warm_up_steps
            if self.config.train.policy.warmup_ratio > 0.0:
                warm_up_steps = int(self.total_grad_steps * self.config.train.policy.warmup_ratio)

            if (
                self.config.train.value.lr_scheduler_type != self.config.train.policy.lr_scheduler_type
                or self.config.train.value.warm_up_steps != self.config.train.policy.warm_up_steps
                or self.config.train.value.warmup_ratio != self.config.train.policy.warmup_ratio
            ):
                log.warning(
                    "Shared policy/value model uses one scheduler; applying policy scheduler settings to both groups."
                )

            self.policy_scheduler = get_scheduler(
                self.config.train.policy.lr_scheduler_type,
                optimizer=self.policy_optimizer,
                num_warmup_steps=warm_up_steps,
                num_training_steps=self.total_grad_steps,
            )

            self.policy_engine, self.policy_optimizer, _, self.policy_scheduler = deepspeed.initialize(
                model=policy_model,
                optimizer=self.policy_optimizer,
                lr_scheduler=self.policy_scheduler,
                config=ds_init_config,
                dist_init_required=True,
                distributed_port=os.environ.get("MASTER_PORT", TORCH_DISTRIBUTED_DEFAULT_PORT),
            )
            self.policy_engine.train()
            self.value_engine = self.policy_engine
            self.value_optimizer = self.policy_optimizer
            self.value_scheduler = self.policy_scheduler
            self._set_policy_adapter_if_shared()

            del policy_model
            gc.collect()
            torch.cuda.empty_cache()
        else:
            # Unfreeze only LoRA adapters
            for name, param in policy_model.named_parameters():
                if "policy_adapter" in name:
                    param.requires_grad = True

            policy_params = []
            for name, param in policy_model.named_parameters():
                if param.requires_grad:
                    if "policy_adapter" in name:
                        policy_params.append(param)

            if self.config.train.offload_optimizer:
                from deepspeed.ops.adam import DeepSpeedCPUAdam

                self.policy_optimizer = DeepSpeedCPUAdam(policy_params, lr=self.config.train.policy.lr)
            else:
                self.policy_optimizer = torch.optim.AdamW(policy_params, lr=self.config.train.policy.lr)

            warm_up_steps = self.config.train.policy.warm_up_steps
            if self.config.train.policy.warmup_ratio > 0.0:
                warm_up_steps = int(self.total_grad_steps * self.config.train.policy.warmup_ratio)

            self.policy_scheduler = get_scheduler(
                self.config.train.policy.lr_scheduler_type,
                optimizer=self.policy_optimizer,
                num_warmup_steps=warm_up_steps,
                num_training_steps=self.total_grad_steps,
            )

            self.policy_engine, self.policy_optimizer, _, self.policy_scheduler = deepspeed.initialize(
                model=policy_model,
                optimizer=self.policy_optimizer,
                lr_scheduler=self.policy_scheduler,
                config=ds_init_config,
                dist_init_required=True,
                distributed_port=os.environ.get("MASTER_PORT", TORCH_DISTRIBUTED_DEFAULT_PORT),
            )
            self.policy_engine.train()

            del policy_model
            gc.collect()
            torch.cuda.empty_cache()

            # -------------------------
            # 3. VALUE
            # -------------------------
            patch_kwargs = {}
            if self.config.model.reward_model_id.startswith("Qwen/Qwen3.5"):
                patch_kwargs["text_config"] = {"num_labels": 1, "id2label": {0: "LABEL_0"}}
            value_model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
                self.config.model.reward_model_id,
                num_labels=1,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                local_files_only=True,
                **patch_kwargs,
            )
            value_model.config.use_cache = False
            value_model.gradient_checkpointing_enable()
            value_model = disable_dropout_in_model(value_model)
            value_model.config.pad_token_id = self.tokenizer.pad_token_id

            for _, param in value_model.named_parameters():
                param.requires_grad = False

            self.value_lora_config = LoraConfig(
                r=self.config.lora.value.r,
                lora_alpha=self.config.lora.value.alpha,
                lora_dropout=self.config.lora.value.dropout,
                bias="none",
                task_type=self.config.lora.value.task_type,
                target_modules=_get_lora_target_modules(self.config.lora.value.target_modules),
                use_rslora=self.config.lora.rslora,
            )

            value_model = get_peft_model(value_model, self.value_lora_config, adapter_name="value_adapter")
            value_model.set_adapter("value_adapter")

            value_params = []
            for name, param in value_model.named_parameters():
                if param.requires_grad:
                    if "value_adapter" in name:
                        value_params.append(param)
                    else:
                        raise ValueError(f"Parameter {name} is not a value adapter parameter.")

            if self.config.train.offload_optimizer:
                from deepspeed.ops.adam import DeepSpeedCPUAdam

                self.value_optimizer = DeepSpeedCPUAdam(value_params, lr=self.config.train.value.lr)
            else:
                self.value_optimizer = torch.optim.AdamW(value_params, lr=self.config.train.value.lr)

            value_warm_up_steps = self.config.train.value.warm_up_steps
            if self.config.train.value.warmup_ratio > 0.0:
                value_warm_up_steps = int(self.total_grad_steps * self.config.train.value.warmup_ratio)

            self.value_scheduler = get_scheduler(
                self.config.train.value.lr_scheduler_type,
                optimizer=self.value_optimizer,
                num_warmup_steps=value_warm_up_steps,
                num_training_steps=self.total_grad_steps,
            )

            self.value_engine, self.value_optimizer, _, self.value_scheduler = deepspeed.initialize(
                model=value_model,
                optimizer=self.value_optimizer,
                lr_scheduler=self.value_scheduler,
                config=ds_init_config,
                dist_init_required=True,
                distributed_port=os.environ.get("MASTER_PORT", TORCH_DISTRIBUTED_DEFAULT_PORT),
            )
            self.value_engine.train()

            del value_model
            gc.collect()
            torch.cuda.empty_cache()

        print("LoRA enabled")

        returns_shape = (1,)
        self.returns_normalizer = RunningMeanStdInPlace(returns_shape).to(self.policy_engine.device)

    def save_lora(self, save_dir: str, folder_name: str = None):
        """
        Save LoRA adapter to disk and notify vLLM actors to load it.
        vLLM will pick up the new adapter on-the-fly during the next request.

        NOTE: With DeepSpeed ZeRO Stage 3, this must be called on ALL ranks
        because GatheredParameters requires all ranks to participate in the collective.
        Only rank 0 actually writes to disk.
        """
        if not self.config.lora.enabled:
            log.warning("save_lora called but LoRA is not enabled. Skipping.")
            return

        model = self.policy_engine.module

        if folder_name is None:
            save_path = os.path.join(save_dir, f"step_{self.grad_step}")
        else:
            save_path = os.path.join(save_dir, folder_name)

        try:
            # All ranks must enter GatheredParameters for the collective to complete
            with deepspeed.zero.GatheredParameters(list(model.parameters()), enabled=(self.deepspeed_stage == 3)):
                # Only rank 0 writes to disk to avoid race conditions
                if self.rank == 0:
                    os.makedirs(save_dir, exist_ok=True)

                    # Save only the LoRA adapter weights
                    model.save_pretrained(save_path)
                    log.info(f"LoRA adapter saved to {save_path}")

        except Exception as e:
            log.error(f"Error broadcasting model: {e}")
            raise

        # Return the full path to the adapter for vLLM to load
        return os.path.join(save_path, "policy_adapter")

    def save_recovery_checkpoint(self, step_dir: str):
        """
        Save optimizer/scheduler recovery state inside an existing step directory.
        """
        self._set_policy_adapter_if_shared()
        recovery_state = {
            "grad_step": self.grad_step,
            "global_step": self.global_step,
            "returns_normalizer_state_dict": self.returns_normalizer.state_dict(),
        }
        recovery_tag = "recovery"
        policy_recovery_dir = os.path.join(step_dir, "policy_engine_recovery")
        value_recovery_dir = os.path.join(step_dir, "value_engine_recovery")

        try:
            self.policy_engine.save_checkpoint(
                policy_recovery_dir,
                tag=recovery_tag,
                client_state=recovery_state,
            )
            if not self.shared_policy_value_model:
                self.value_engine.save_checkpoint(
                    value_recovery_dir,
                    tag=recovery_tag,
                    client_state=recovery_state,
                )

        except Exception as e:
            log.error(f"Error saving recovery checkpoint: {e}")
            raise

    def load_latest_checkpoint(self, latest_save_path: str):
        """
        Load policy/value DeepSpeed checkpoints from a shared `latest` directory.
        This restores model + optimizer/scheduler state for crash recovery.
        """
        self._set_policy_adapter_if_shared()
        policy_ckpt_dir = os.path.join(latest_save_path, "policy_engine_recovery")
        value_ckpt_dir = os.path.join(latest_save_path, "value_engine_recovery")
        # DeepSpeed stores a "latest" pointer file in save_dir. Using tag="latest"
        # collides with that filename on save, so we use "recovery".
        policy_load_path, policy_client_state = self._load_checkpoint_with_torch26_compat(
            self.policy_engine, policy_ckpt_dir, tag="recovery"
        )
        if self.shared_policy_value_model:
            value_load_path = policy_load_path
        else:
            value_load_path, _ = self._load_checkpoint_with_torch26_compat(
                self.value_engine, value_ckpt_dir, tag="recovery"
            )

        if policy_load_path is None:
            raise FileNotFoundError(f"Could not load policy checkpoint from {policy_ckpt_dir}")
        if value_load_path is None:
            raise FileNotFoundError(f"Could not load value checkpoint from {value_ckpt_dir}")

        if policy_client_state is not None:
            self.grad_step = policy_client_state.get("grad_step", self.grad_step)
            self.global_step = policy_client_state.get("global_step", self.global_step)
            returns_normalizer_state = policy_client_state.get("returns_normalizer_state_dict", None)
            if returns_normalizer_state is not None:
                self.returns_normalizer.load_state_dict(returns_normalizer_state)
                log.info("Returns normalizer successfully loaded.")
        self._set_policy_adapter_if_shared()

        log.info(
            f"Loaded latest checkpoint from {latest_save_path} "
            f"(global_step={self.global_step}, grad_step={self.grad_step})"
        )

        return {
            "global_step": self.global_step,
            "grad_step": self.grad_step,
        }

    def _load_checkpoint_with_torch26_compat(self, engine, load_dir: str, tag: str):
        """
        Torch 2.6 changed the default of `torch.load` to `weights_only=True`, which
        rejects DeepSpeed checkpoints containing non-tensor metadata classes such as
        `ZeroStageEnum`, `LossScaler`, and `deepspeed.utils.tensor_fragment.fragment_address`.

        DeepSpeed's `torch_checkpoint_engine` calls `torch.load` without specifying
        `weights_only`, so we can't pass it through. Since we trust our own
        checkpoints, temporarily monkey-patch `torch.load` to default
        `weights_only=False` for the duration of the engine load.
        """
        original_torch_load = torch.load

        def _trusted_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_torch_load(*args, **kwargs)

        torch.load = _trusted_torch_load
        try:
            return engine.load_checkpoint(load_dir, tag=tag)
        finally:
            torch.load = original_torch_load

    def train(self, rollouts):
        """
        Train on a fresh batch of environment rollouts, each possibly multi-step.

        rollouts: List of episodes, where each episode is a list:
        [
            (obs_0, act_0, rew_0),
            (obs_1, act_1, rew_1),
            ...
            (obs_{T-1}, act_{T-1}, rew_{T-1})
        ]

        Each GPU process will process `local_rollout_batch_size` number of rollouts.
        """
        # split the rollouts according to the rank
        rollouts = rollouts[
            self.rank
            * self.config.train.local_rollout_batch_size : (self.rank + 1)
            * self.config.train.local_rollout_batch_size
        ]

        print(f"Training on {len(rollouts)} rollouts in rank: {self.rank}")

        with self.timing.timeit("train_full_batch"):
            # 1) Flatten & tokenize rollouts, collect queries/responses, etc.
            #    Also compute Values for each step + next step to do GAE
            with self.timing.timeit("preprocess_rollouts"):
                (
                    all_queries,
                    all_responses,
                    all_rewards,
                    all_kl,
                    all_raw_rewards,
                    all_values,
                    all_advantages,
                    all_returns,
                    all_logprobs,
                    all_vllm_logprobs,
                ) = self._preprocess_rollouts_with_gae(rollouts)

            assert torch.allclose(all_rewards, all_raw_rewards - self.config.train.beta * all_kl)

            batch_size = all_queries.shape[0]

            # 2) PPO-like update
            advantages = all_advantages  # shape [B]
            returns = all_returns  # shape [B]
            old_logprobs = all_logprobs if not self.config.train.use_vllm_logprobs else all_vllm_logprobs  # shape [B]
            old_values = all_values  # shape [B]

            all_queries_responses = torch.cat((all_queries, all_responses), dim=1)
            context_length = all_queries.shape[1]

            # Compute PPO batches for epoch
            number_of_minibatches = batch_size // self.config.train.local_mini_batch_size
            # Compute number of micro batches per minibatch for gradient accumulation
            number_of_microbatches = (
                self.config.train.local_mini_batch_size // self.config.train.per_device_train_batch_size
            )

            # setup stats tracking
            stats_shape = (
                self.config.train.num_train_epochs,
                number_of_minibatches,
                number_of_microbatches,
            )

            policy_loss_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            value_loss_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            entropy_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            approxkl_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            pg_clipfrac_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            vf_clipfrac_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            ratio_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
            grad_norm_shape = (
                self.config.train.num_train_epochs,
                number_of_minibatches,
            )
            policy_grad_norm_stats = torch.zeros(grad_norm_shape, device=self.policy_engine.device)
            value_grad_norm_stats = torch.zeros(grad_norm_shape, device=self.policy_engine.device)
            local_metrics = torch.zeros((24,), device=self.policy_engine.device)

            with self.timing.timeit("ppo_epochs"):
                for epoch_idx in range(self.config.train.num_train_epochs):
                    idxs = np.random.permutation(batch_size)
                    minibatch_idx = 0
                    for start in range(0, batch_size, self.config.train.local_mini_batch_size):
                        end = start + self.config.train.local_mini_batch_size
                        mb_inds = idxs[start:end]
                        gradient_accumulation_idx = 0

                        # Clear memory between minibatches
                        torch.cuda.empty_cache()

                        for micro_start in range(0, len(mb_inds), self.config.train.per_device_train_batch_size):
                            with self.timing.timeit("indexing"):
                                micro_end = micro_start + self.config.train.per_device_train_batch_size
                                micro_mb_inds = mb_inds[micro_start:micro_end]

                                # Create microbatch tensors and immediately move to device to avoid CPU memory build-up
                                mb_queries = all_queries[micro_mb_inds]
                                mb_responses = all_responses[micro_mb_inds]
                                mb_queries_responses = all_queries_responses[micro_mb_inds]

                                mb_advantages = advantages[micro_mb_inds]
                                mb_returns = returns[micro_mb_inds]
                                mb_old_logprobs = old_logprobs[micro_mb_inds]
                                mb_values = old_values[micro_mb_inds]

                            # Forward pass policy
                            with self.timing.timeit("policy_forward"):
                                self._set_policy_adapter_if_shared()
                                new_logprobs, entropy = self._log_probs(
                                    self.policy_engine.module,
                                    mb_queries_responses,
                                    mb_responses,
                                    self.tokenizer.pad_token_id,
                                    context_length,
                                    self.config.agent.actor.sampling_params.temperature,
                                    need_grad=True,
                                    return_entropy=True,
                                )

                                logprobs_diff = new_logprobs - mb_old_logprobs
                                ratio = torch.exp(logprobs_diff)
                                pg_losses1 = -mb_advantages * ratio
                                pg_losses2 = -mb_advantages * torch.clamp(
                                    ratio,
                                    1.0 - self.config.train.cliprange_upper,
                                    1.0 + self.config.train.cliprange_lower,
                                )
                                policy_loss = torch.max(pg_losses1, pg_losses2).mean()

                            with self.timing.timeit("policy_backward"):
                                self.policy_engine.backward(
                                    policy_loss - self.config.train.entropy_coef * entropy.mean()
                                )

                            # Forward pass value
                            with self.timing.timeit("value_forward"):
                                values = self._forward_value(
                                    self.value_engine.module,
                                    mb_queries,
                                    self.tokenizer.pad_token_id,
                                )
                                values_clipped = torch.clamp(
                                    values,
                                    mb_values - self.config.train.cliprange_value,
                                    mb_values + self.config.train.cliprange_value,
                                )
                                vf_losses1 = torch.square(values - mb_returns)
                                vf_losses2 = torch.square(values_clipped - mb_returns)
                                vf_loss_max = torch.max(vf_losses1, vf_losses2)
                                value_loss = 0.5 * vf_loss_max.mean()

                            with self.timing.timeit("value_backward"):
                                self.value_engine.backward(self.config.train.vf_coef * value_loss)

                            with self.timing.timeit("stats"):
                                with torch.no_grad():
                                    vf_clipfrac = (vf_losses2 > vf_losses1).float().mean()
                                    pg_clipfrac = (pg_losses2 > pg_losses1).float().mean()
                                    approxkl = 0.5 * (logprobs_diff**2).mean()
                                    approxkl_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = approxkl
                                    policy_loss_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = policy_loss
                                    value_loss_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = value_loss
                                    entropy_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = entropy.mean()
                                    pg_clipfrac_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_clipfrac
                                    vf_clipfrac_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_clipfrac
                                    ratio_stats[epoch_idx, minibatch_idx, gradient_accumulation_idx] = ratio.mean()

                            gradient_accumulation_idx += 1

                        with self.timing.timeit("policy_step"):
                            if self.shared_policy_value_model:
                                self._set_policy_adapter_if_shared()
                                policy_grad_norm = self._shared_adapter_grad_norm(("policy_adapter",))
                                self._set_value_adapter_if_shared()
                                value_grad_norm = self._shared_adapter_grad_norm(("value_adapter", "value_head"))
                                self.policy_engine.step()
                            else:
                                self.policy_engine.step()
                                policy_grad_norm = self.policy_engine.get_global_grad_norm()
                            policy_grad_norm_stats[epoch_idx, minibatch_idx] = float(policy_grad_norm)

                        with self.timing.timeit("value_step"):
                            if self.shared_policy_value_model:
                                # In shared mode we already stepped once above and collected
                                # adapter-specific norms from pre-step gradients.
                                pass
                            else:
                                self.value_engine.step()
                                value_grad_norm = self.value_engine.get_global_grad_norm()
                            value_grad_norm_stats[epoch_idx, minibatch_idx] = float(value_grad_norm)

                        minibatch_idx += 1
                        self.grad_step += 1
                        # Clean up after processing a minibatch
                        del mb_inds
                        torch.cuda.empty_cache()

                    # End of an epoch, possible cleanup
                    gc.collect()
                    torch.cuda.empty_cache()

            self.global_step += 1

            # Calculate metrics
            with self.timing.timeit("metrics_calculation"):
                with torch.no_grad():
                    local_metrics[0] = approxkl_stats.mean()
                    local_metrics[1] = pg_clipfrac_stats.mean()
                    local_metrics[2] = ratio_stats.mean()
                    local_metrics[3] = ratio_stats.var()
                    local_metrics[4] = policy_loss_stats.mean()
                    local_metrics[5] = value_loss_stats.mean()
                    local_metrics[6] = vf_clipfrac_stats.mean()
                    local_metrics[7] = all_rewards.mean()
                    local_metrics[8] = all_raw_rewards.mean()
                    local_metrics[9] = all_advantages.mean()
                    local_metrics[10] = torch.abs(all_logprobs - all_vllm_logprobs).max()
                    local_metrics[11] = torch.abs(all_logprobs - all_vllm_logprobs).mean()
                    local_metrics[12] = all_kl.mean()
                    log_ratio = all_logprobs - all_vllm_logprobs
                    local_metrics[13] = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
                    local_metrics[14] = policy_grad_norm_stats.mean()
                    local_metrics[15] = value_grad_norm_stats.mean()
                    local_metrics[16] = policy_grad_norm_stats.max()
                    local_metrics[17] = value_grad_norm_stats.max()
                    ppl_old = torch.exp(-all_logprobs.mean())
                    local_metrics[18] = ppl_old
                    ppl_vllm = torch.exp(-all_vllm_logprobs.mean())
                    local_metrics[19] = ppl_vllm
                    local_metrics[20] = ppl_old / ppl_vllm
                    local_metrics[21] = entropy_stats.mean()

                    local_metrics /= dist.get_world_size()
                    dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM)
                    global_metrics = local_metrics.tolist()

                    metrics = {
                        "policy/approxkl_avg": global_metrics[0],
                        "policy/clipfrac_avg": global_metrics[1],
                        "policy/ratio": global_metrics[2],
                        "policy/ratio_var": global_metrics[3],
                        "policy/ppl_old": global_metrics[18],
                        "policy/ppl_vllm": global_metrics[19],
                        "policy/ppl_ratio": global_metrics[20],
                        "policy/entropy_avg": global_metrics[21],
                        "loss/policy_avg": global_metrics[4],
                        "loss/value_avg": global_metrics[5],
                        "val/clipfrac_avg": global_metrics[6],
                        "val/rewards_plus_kl_avg": global_metrics[7],
                        "val/rewards_avg": global_metrics[8],
                        "val/advantages_avg": global_metrics[9],
                        "val/kl_avg": global_metrics[12],
                        "policy_lr": self.policy_optimizer.param_groups[0]["lr"],
                        "value_lr": (
                            self.policy_optimizer.param_groups[1]["lr"]
                            if self.shared_policy_value_model
                            else self.value_optimizer.param_groups[0]["lr"]
                        ),
                        "max_log_prob_diff": global_metrics[10],
                        "mean_log_prob_diff": global_metrics[11],
                        "vllm_kl": global_metrics[13],
                        "policy/grad_norm_avg": global_metrics[14],
                        "value/grad_norm_avg": global_metrics[15],
                        "policy/grad_norm_max": global_metrics[16],
                        "value/grad_norm_max": global_metrics[17],
                        "train/grad_step": self.grad_step,
                    }

                    if self.rank == 0:
                        print_rich_single_line_metrics(metrics)

            # Final cleanup at the end of training
            with self.timing.timeit("final_cleanup"):
                del (
                    global_metrics,
                    all_queries,
                    all_responses,
                    all_rewards,
                    all_raw_rewards,
                    all_values,
                    all_advantages,
                    all_returns,
                    all_logprobs,
                    all_queries_responses,
                    policy_loss_stats,
                    value_loss_stats,
                    entropy_stats,
                    approxkl_stats,
                    pg_clipfrac_stats,
                    vf_clipfrac_stats,
                    ratio_stats,
                    policy_grad_norm_stats,
                    value_grad_norm_stats,
                    local_metrics,
                )
                gc.collect()
                torch.cuda.empty_cache()

        # Print timing information after training
        if self.rank == 0:
            print(f"\nTiming information for step {self.global_step}:")
            print(self.timing.tree_str())

        return metrics

    # ----------------------------------------------------------------
    # Helper methods
    # ----------------------------------------------------------------

    @torch.no_grad()
    def _preprocess_rollouts_with_gae(self, rollouts):
        """
        Convert multi-step environment rollouts into flattened tensors for training.

        Returns:
            Tuple of tensors:
                - queries: shape [B, seq_q]
                - responses: shape [B, seq_r]
                - rewards_with_kl: shape [B]
                - kl: shape [B]
                - raw_rewards: shape [B]
                - values: shape [B]
                - advantages: shape [B]
                - returns: shape [B] (targets for value network)
                - old_logprobs: shape [B]
                - vllm_logprobs: shape [B]
        """
        device = self.policy_engine.device

        # Step 1: Prepare episode data
        with self.timing.timeit("prepare_data"):
            batch_data = self._prepare_episode_data(rollouts, device)

        # Step 2: Forward pass to get values and compute KL rewards
        with self.timing.timeit("values_and_kl_rewards"):
            processed_data = self._process_batch_data(batch_data)

        # Step 3: Compute advantages and returns
        with self.timing.timeit("advantages_and_returns"):
            advantages, returns = self._compute_advantages_and_returns(processed_data)

        # Step 4: Flatten all tensors for training
        with self.timing.timeit("flatten_tensors"):
            flattened_data = self._flatten_tensors(processed_data, advantages, returns)

        # Clean up memory
        torch.cuda.empty_cache()

        return flattened_data

    def _prepare_episode_data(self, rollouts, device):
        """Extract and tensorize episode data from rollouts."""
        batch_ep_queries = []
        batch_ep_responses = []
        batch_ep_rewards = []
        batch_ep_truncated = []
        batch_ep_dones = []
        batch_ep_lps = []

        # Compute max lengths across all episodes in batch
        max_obs_length = max([len(o) for e in rollouts for (o, *_) in e])
        max_act_length = max([len(a) for e in rollouts for (_, a, *_) in e])

        for episode in rollouts:
            ep_queries, ep_responses = [], []
            ep_rewards, ep_truncated = [], []
            ep_dones, ep_lps = [], []

            for obs, act, rew, trunc, done, lp in episode:
                # Pad observations and actions to consistent lengths within batch
                obs_padded = [self.tokenizer.pad_token_id] * (max_obs_length - len(obs)) + obs
                act_padded = list(act) + [self.tokenizer.pad_token_id] * (max_act_length - len(act))

                ep_queries.append(obs_padded)
                ep_responses.append(act_padded)
                ep_rewards.append(rew)
                ep_truncated.append(trunc)
                ep_dones.append(done)
                ep_lps.append(lp)

            batch_ep_queries.append(ep_queries)
            batch_ep_responses.append(ep_responses)
            batch_ep_rewards.append(ep_rewards)
            batch_ep_truncated.append(ep_truncated)
            batch_ep_dones.append(ep_dones)
            batch_ep_lps.append(ep_lps)

        # Tensorize all data
        return {
            "queries": torch.tensor(batch_ep_queries, device=device),
            "responses": torch.tensor(batch_ep_responses, device=device),
            "rewards": torch.tensor(batch_ep_rewards, device=device).float(),
            "truncated": torch.tensor(batch_ep_truncated, device=device),
            "dones": torch.tensor(batch_ep_dones, device=device),
            "lps": torch.tensor(batch_ep_lps, device=device),
        }

    def _process_batch_data(self, batch_data):
        """Process batch data through model to get values and compute KL-adjusted rewards."""
        batch_ep_values = []
        batch_ep_values_next = []
        batch_ep_rewards_pls_kl = []
        batch_old_logprobs = []
        batch_ep_kl = []

        batch_size = self.config.train.local_rollout_forward_batch_size
        num_episodes = batch_data["queries"].shape[0]

        for i in range(0, num_episodes, batch_size):
            # Extract mini-batch
            mb_data = {k: v[i : i + batch_size] for k, v in batch_data.items()}

            # Get value predictions
            mb_values = self._compute_values_chunked(mb_data)

            # Compute log probabilities and KL divergence
            mb_logprobs, mb_rewards_with_kl, kl = self._compute_logprobs_and_kl_chunked(mb_data)

            # Store results
            batch_old_logprobs.append(mb_logprobs["old"])
            batch_ep_values.append(mb_values["current"])
            batch_ep_values_next.append(mb_values["next"])
            batch_ep_rewards_pls_kl.append(mb_rewards_with_kl)
            batch_ep_kl.append(kl)

        # Concatenate results
        processed_data = batch_data.copy()
        processed_data.update(
            {
                "old_logprobs": torch.cat(batch_old_logprobs, dim=0),
                "values": torch.cat(batch_ep_values, dim=0),
                "values_next": torch.cat(batch_ep_values_next, dim=0),
                "rewards_with_kl": torch.cat(batch_ep_rewards_pls_kl, dim=0),
                "kl": torch.cat(batch_ep_kl, dim=0),
            }
        )

        # Cut last time step from all tensors (used only for bootstrapping)
        for key in ["queries", "responses", "rewards", "truncated", "dones", "lps"]:
            processed_data[key] = processed_data[key][:, :-1]

        return processed_data

    def _compute_values_chunked(self, mb_data):
        """Compute value predictions for current and next states with chunking."""
        mb_ep_queries = mb_data["queries"]
        mb_E, Tp1 = mb_ep_queries.shape[:2]

        # Get rollout chunk size from config, default to 32
        rollout_chunk = getattr(self.config.train, "rollout_chunk", 32)

        # Process in chunks along the time dimension
        value_chunks = []
        for t_start in range(0, Tp1, rollout_chunk):
            t_end = min(t_start + rollout_chunk, Tp1)

            if Tp1 - t_end == 1:
                t_end += 1

            # Extract chunk
            chunk_queries = mb_ep_queries[:, t_start:t_end]  # [mb_E, chunk_size, seq_len]

            # Forward pass through value network
            chunk_values = self._forward_value(
                self.value_engine.module,
                chunk_queries.flatten(0, 1),  # [mb_E * chunk_size, seq_len]
                self.tokenizer.pad_token_id,
            )

            # Reshape back to [mb_E, chunk_size]
            chunk_values = chunk_values.view(mb_E, t_end - t_start)
            value_chunks.append(chunk_values)

            # Clear memory after each chunk
            del chunk_queries, chunk_values
            torch.cuda.empty_cache()

            if t_end == Tp1:
                break

        # Concatenate all chunks
        mb_value = torch.cat(value_chunks, dim=1)  # [mb_E, Tp1]

        # Clean up
        del value_chunks
        torch.cuda.empty_cache()

        return {"current": mb_value[:, :-1], "next": mb_value[:, 1:]}

    def _compute_logprobs_and_kl_chunked(self, mb_data):
        """Compute log probabilities and KL-adjusted rewards with chunking."""
        mb_ep_queries = mb_data["queries"][:, :-1]  # Cut last timestep
        mb_ep_responses = mb_data["responses"][:, :-1]  # Cut last timestep
        mb_ep_rewards = mb_data["rewards"][:, :-1].clone()  # Cut last timestep

        # Combine queries and responses for context
        mb_queries_responses = torch.cat((mb_ep_queries, mb_ep_responses), -1)
        context_length = mb_ep_queries.shape[-1]
        mb_E, T = mb_queries_responses.shape[:2]

        # Get rollout chunk size from config, default to 32
        rollout_chunk = getattr(self.config.train, "rollout_chunk", 32)

        # Process in chunks along the time dimension
        old_logprob_chunks = []
        ref_logprob_chunks = []

        for t_start in range(0, T, rollout_chunk):
            t_end = min(t_start + rollout_chunk, T)

            # Extract chunks
            chunk_queries_responses = mb_queries_responses[:, t_start:t_end]  # [mb_E, chunk_size, seq_len]
            chunk_responses = mb_ep_responses[:, t_start:t_end]  # [mb_E, chunk_size, resp_len]

            # Flatten for processing
            flat_queries_responses = chunk_queries_responses.flatten(0, 1)  # [mb_E * chunk_size, seq_len]
            flat_responses = chunk_responses.flatten(0, 1)  # [mb_E * chunk_size, resp_len]

            # Compute log probabilities from policy
            self._set_policy_adapter_if_shared()
            chunk_old_logprobs = self._log_probs(
                self.policy_engine.module,
                flat_queries_responses,
                flat_responses,
                self.tokenizer.pad_token_id,
                context_length,
                self.config.agent.actor.sampling_params.temperature,
            ).view(mb_E, t_end - t_start)

            # Compute reference log probabilities
            if self.config.lora.enabled:
                self.policy_engine.eval()
                with self.policy_engine.disable_adapter():
                    chunk_ref_logprobs = self._log_probs(
                        self.policy_engine.module,
                        flat_queries_responses,
                        flat_responses,
                        self.tokenizer.pad_token_id,
                        context_length,
                        self.config.agent.actor.sampling_params.temperature,
                    ).view(mb_E, t_end - t_start)
                self.policy_engine.train()
            else:
                chunk_ref_logprobs = self._log_probs(
                    self.ref_policy,
                    flat_queries_responses,
                    flat_responses,
                    self.tokenizer.pad_token_id,
                    context_length,
                    self.config.agent.actor.sampling_params.temperature,
                ).view(mb_E, t_end - t_start)

            old_logprob_chunks.append(chunk_old_logprobs)
            ref_logprob_chunks.append(chunk_ref_logprobs)

            # Clear memory after each chunk
            del chunk_queries_responses, chunk_responses, flat_queries_responses, flat_responses
            del chunk_old_logprobs, chunk_ref_logprobs
            torch.cuda.empty_cache()

        # Concatenate all chunks
        old_logprobs = torch.cat(old_logprob_chunks, dim=1)  # [mb_E, T]
        ref_logprobs = torch.cat(ref_logprob_chunks, dim=1)  # [mb_E, T]

        # Clean up
        del old_logprob_chunks, ref_logprob_chunks
        torch.cuda.empty_cache()

        # Compute KL divergence and adjust rewards
        kl = old_logprobs - ref_logprobs
        mb_ep_rewards_with_kl = mb_ep_rewards - self.config.train.beta * kl

        return {"old": old_logprobs}, mb_ep_rewards_with_kl, kl

    def _compute_advantages_and_returns(self, data):
        """Compute advantages using GAE and returns for value function targets."""
        # Handle value normalization if enabled
        if self.config.train.normalize_returns:
            denorm_values = data["values"].clone()
            denorm_values_next = data["values_next"].clone()
            self.returns_normalizer(denorm_values, denormalize=True)
            self.returns_normalizer(denorm_values_next, denormalize=True)
        else:
            denorm_values = data["values"]
            denorm_values_next = data["values_next"]

        # Apply reward whitening if configured
        rewards_for_gae = data["rewards_with_kl"]
        if self.config.train.whiten_rewards:
            rewards_for_gae = masked_whiten(rewards_for_gae, shift_mean=False)

        # Compute advantages using GAE
        advantages = self._gae_advantages(
            rewards=rewards_for_gae,
            truncated=data["truncated"],
            values=denorm_values,
            values_next=denorm_values_next,
            dones=data["dones"],
        )

        # Compute returns (value targets)
        returns = denorm_values + advantages

        # Normalize returns if configured
        if self.config.train.normalize_returns:
            self.returns_normalizer(returns.view(-1))

        # Normalize advantages
        advantages = masked_whiten(advantages)

        return advantages, returns

    def _flatten_tensors(self, data, advantages, returns):
        """Flatten all tensors for training."""
        return (
            data["queries"].flatten(0, 1),
            data["responses"].flatten(0, 1),
            data["rewards_with_kl"].flatten(0, 1),
            data["kl"].flatten(0, 1),
            data["rewards"].flatten(0, 1),
            data["values"].flatten(0, 1),
            advantages.flatten(0, 1),
            returns.flatten(0, 1),
            data["old_logprobs"].flatten(0, 1),
            data["lps"].flatten(0, 1),
        )

    def _gae_advantages(self, rewards, truncated, values, values_next, dones):
        T = rewards.shape[1]

        gamma = self.config.train.gamma
        lam = self.config.train.lam

        lastgaelam = 0
        advantages_reversed = []
        for t in reversed(range(T)):
            # on truncation (timeout), bootstrap with v[:, t] instead of v[:, t + 1], since v[:, t + 1] is from the next episode
            # see: https://github.com/alex-petrenko/sample-factory/blob/master/sample_factory/algo/learning/learner.py#L977-L987
            r_t = rewards[:, t] + gamma * truncated[:, t] * values[:, t]
            delta = r_t + gamma * ~dones[:, t] * values_next[:, t] - values[:, t]
            lastgaelam = delta + gamma * lam * ~dones[:, t] * lastgaelam
            advantages_reversed.append(lastgaelam)

        # Clean up intermediate tensors
        del r_t, delta, lastgaelam

        advantages = torch.stack(advantages_reversed[::-1], axis=1)

        # Clean up the list of tensors
        del advantages_reversed

        return advantages

    def _log_probs(
        self,
        model,
        all_queries_responses: torch.LongTensor,
        responses: torch.LongTensor,
        pad_token_id: int,
        context_length: int,
        temperature: float,
        need_grad: bool = False,
        return_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Call forward through model + post-processing.
        """
        attention_mask = all_queries_responses != pad_token_id
        position_ids = attention_mask.cumsum(1) - attention_mask.long()
        input_ids = torch.masked_fill(all_queries_responses, ~attention_mask, 0)  # sets ignored input ids to 0
        token_type_kwargs = _text_token_type_kwargs(model, input_ids)
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
            output_hidden_states=True,  # TODO: check if this is needed
            **token_type_kwargs,
        )

        # Check if logits have gradients when they should
        if not output.logits.requires_grad and need_grad:
            print("WARNING: model output logits do not have requires_grad=True")
            # Check if any parameters require gradients
            has_params_with_grad = any(p.requires_grad for p in model.parameters())
            print(f"Model has parameters with requires_grad=True: {has_params_with_grad}")

        logits = output.logits[
            :, context_length - 1 : -1
        ]  # context_length - 1 since the last token of the state predicts the first token of the action
        logits /= temperature + 1e-9

        # Warp logits if needed
        if self.config.agent.actor.sampling_params.top_p < 1.0:
            warped_logits = []
            for t in range(logits.shape[1]):
                warped = self.top_p_logits_warper(input_ids, logits[:, t, :])
                warped_logits.append(warped)
            logits = torch.stack(warped_logits, dim=1)

        all_logprob = F.log_softmax(logits, dim=-1)
        token_entropy = None
        if return_entropy:
            token_entropy = -(all_logprob.exp() * all_logprob).sum(dim=-1)
        logprob = torch.gather(all_logprob, 2, responses.unsqueeze(-1)).squeeze(-1)

        del output, all_logprob, logits

        # postprocess responses
        responses = truncate_response(self.config.generation_config.stop_token_id, pad_token_id, responses)
        if (
            "llama" in self.config.model.agent_model_id.lower()
            and self.config.generation_config.eom_token_id is not None
        ):
            responses = truncate_response(self.config.generation_config.eom_token_id, pad_token_id, responses)

        # mask invalid log probs
        sequence_lengths = first_true_indices(responses == pad_token_id) - 1
        response_idxs = torch.arange(responses.shape[1], device=responses.device).repeat(responses.shape[0], 1)
        padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
        logprob = torch.masked_fill(logprob, padding_mask, INVALID_LOGPROB)

        if return_entropy:
            token_entropy = torch.masked_fill(token_entropy, padding_mask, 0.0)

        seq_logprob = logprob.sum(dim=1)
        if not return_entropy:
            # Free memory as we no longer need these tensors
            del sequence_lengths, response_idxs, padding_mask
            return seq_logprob

        valid_token_count = (~padding_mask).sum(dim=1).clamp_min(1)
        seq_entropy = token_entropy.sum(dim=1) / valid_token_count

        # Clean up more tensors
        del sequence_lengths, response_idxs, padding_mask, token_entropy, valid_token_count

        return seq_logprob, seq_entropy

    def _forward_value(self, value_model, queries, pad_token_id):
        """
        Forward pass on the value model to get V(s).
        Returns scalar value prediction for each input.

        Instead of using a sequence classification model, we now use the language model
        with a value head to produce the value estimate.
        """
        # Create an attention mask where tokens that are not padding have a value of 1, and padding tokens have a value of 0
        attention_mask = queries != pad_token_id  # B x T

        # Calculate position IDs for each token, considering the cumulative sum of the attention mask (to exclude padding)
        position_ids = attention_mask.cumsum(1) - attention_mask.long()  # exclusive cumsum, B x T

        # Replace padding tokens with zeros in the input IDs (so padding tokens won't affect the model's processing)
        # Jens: I'm not sure if this is necessary to do since attention mask should already nullify any padding token effects?
        input_ids = torch.masked_fill(queries, ~attention_mask, 0)
        token_type_kwargs = _text_token_type_kwargs(value_model, input_ids)
        self._set_value_adapter_if_shared()

        if self.shared_policy_value_model:
            # Call only the backbone to avoid the unnecessary LM head projection.
            backbone = value_model.base_model.model
            output = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
                use_cache=False,
                output_hidden_states=True,
                **token_type_kwargs,
            )
            hidden_states = output.hidden_states[-1]
            last_token_idx = attention_mask.long().sum(dim=1) - 1
            last_token_idx = torch.clamp(last_token_idx, min=0)
            pooled_hidden = hidden_states[
                torch.arange(hidden_states.size(0), device=hidden_states.device), last_token_idx
            ]
            result = value_model.value_head(pooled_hidden).squeeze(-1)
            del hidden_states, last_token_idx, pooled_hidden
        else:
            output = value_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
                use_cache=False,
                output_hidden_states=False,
                **token_type_kwargs,
            )
            result = output["logits"].squeeze(-1)

        # Free memory
        del output, attention_mask, position_ids, input_ids

        return result
