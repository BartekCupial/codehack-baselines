import gc
import logging
import os

import deepspeed
import numpy as np
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from deepspeed import TORCH_DISTRIBUTED_DEFAULT_PORT
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from transformers.integrations import HfDeepSpeedConfig

from codehack_baselines.utils.deepspeed import get_train_ds_config
from codehack_baselines.utils.logging import print_rich_single_line_metrics
from codehack_baselines.utils.ray import RayProcess
from codehack_baselines.utils.timing import Timing
from codehack_baselines.utils.training import disable_dropout_in_model

log = logging.getLogger(__name__)


@ray.remote(num_gpus=1)
class SFTTrainer(RayProcess):
    """
    A supervised fine-tuning trainer using DeepSpeed for distributed, memory-efficient training.
    """

    def __init__(
        self,
        world_size,
        rank,
        local_rank,
        master_addr,
        master_port,
        config,
        num_training_steps=None,
    ):
        """Initialize the SFT trainer."""
        super().__init__(world_size, rank, local_rank, master_addr, master_port)

        self.config = config

        self.config.train.mini_batch_size = int(config.train.local_mini_batch_size * self.world_size)
        policy_id = f"{master_addr}_{master_port}_{world_size}_{rank}_{local_rank}"
        self.timing = Timing(name=f"SFT Trainer {policy_id} profile")

        # Setup tokenizer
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
        self.num_training_steps = num_training_steps

        self.global_step = 0

    def from_pretrained(self):
        # ===========================================
        # LoRA mode, using single model with policy + value adapters
        # ===========================================
        ds_config = get_train_ds_config(self.config)
        if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
            dschf = HfDeepSpeedConfig(ds_config)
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
            target_modules=list(self.config.lora.policy.target_modules),
            use_rslora=self.config.lora.rslora,
        )

        policy_model = get_peft_model(policy_model, self.policy_lora_config, adapter_name="policy_adapter")
        policy_model.set_adapter("policy_adapter")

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
        if self.config.train.policy.warmup_ratio >= 0.0:
            warm_up_steps = int(self.num_training_steps * self.config.train.policy.warmup_ratio)

        self.policy_scheduler = get_scheduler(
            self.config.train.policy.lr_scheduler_type,
            optimizer=self.policy_optimizer,
            num_warmup_steps=warm_up_steps,
            num_training_steps=self.num_training_steps,
        )

        self.policy_engine, self.policy_optimizer, _, self.policy_scheduler = deepspeed.initialize(
            model=policy_model,
            optimizer=self.policy_optimizer,
            lr_scheduler=self.policy_scheduler,
            config=ds_config,
            dist_init_required=True,
            distributed_port=os.environ.get("MASTER_PORT", TORCH_DISTRIBUTED_DEFAULT_PORT),
        )
        self.policy_engine.train()

        del policy_model
        gc.collect()
        torch.cuda.empty_cache()

    def save_lora(self, save_dir: str):
        """
        Save LoRA adapter to disk and notify vLLM actors to load it.
        vLLM will pick up the new adapter on-the-fly during the next request.

        NOTE: With DeepSpeed ZeRO Stage 3, this must be called on ALL ranks
        because GatheredParameters requires all ranks to participate in the collective.
        Only rank 0 actually writes to disk.
        """
        if not self.config.lora.enabled:
            log.warning("_broadcast_model called but LoRA is not enabled. Skipping.")
            return

        model = self.policy_engine.module

        save_path = os.path.join(save_dir, f"step_{self.global_step}")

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

        # PEFT save_pretrained creates a subdirectory with the adapter name
        # Return the full path to the adapter for vLLM to load
        return os.path.join(save_path, "policy_adapter")

    def global_step(self):
        return self.global_step

    def _get_model_max_length(self) -> int:
        """Resolve the model context window across different config layouts."""
        config = self.policy_engine.module.config
        candidate_configs = [config]

        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                text_config = get_text_config()
            except TypeError:
                text_config = None

            if text_config is not None and text_config not in candidate_configs:
                candidate_configs.append(text_config)

        text_config = getattr(config, "text_config", None)
        if text_config is not None and text_config not in candidate_configs:
            candidate_configs.append(text_config)

        for candidate_config in candidate_configs:
            max_length = getattr(candidate_config, "max_position_embeddings", None)
            if isinstance(max_length, int) and max_length > 0:
                return max_length

        tokenizer_max_length = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_max_length, int) and tokenizer_max_length > 0 and tokenizer_max_length < 1_000_000_000:
            return tokenizer_max_length

        raise AttributeError(f"Could not determine max model length from config type {type(config).__name__}")

    def train(self, data):
        """Train on a batch of observation-action pairs for next token prediction."""
        log.info(f"Training on {len(data)} samples in rank: {self.rank}")

        # Step 1: Preprocess data
        with self.timing.timeit("preprocess_data"):
            all_queries, all_responses, all_loss_mask = self._preprocess_data(data)

            del data
            gc.collect()
            torch.cuda.empty_cache()

        # Step 2: Calculate batch dimensions
        batch_size = all_queries.shape[0]
        context_length = all_queries.shape[1]

        # Create combined input sequences
        all_queries_responses = torch.cat((all_queries, all_responses), dim=1)

        combined_seq_length = all_queries_responses.shape[1]
        model_max_length = self._get_model_max_length()

        # Ensure sequence length is valid
        assert context_length > 0, f"Invalid context length: {context_length}"
        assert (
            combined_seq_length <= model_max_length
        ), f"Combined sequence length {combined_seq_length} exceeds model max length {model_max_length}"

        # Make sure the batch size is divisible by the minibatch size
        if batch_size % self.config.train.local_mini_batch_size != 0:
            divisible_batch_size = (
                batch_size // self.config.train.local_mini_batch_size
            ) * self.config.train.local_mini_batch_size
            log.info(
                f"Truncating batch from {batch_size} to {divisible_batch_size} to ensure divisibility by local_mini_batch_size"
            )

            all_queries = all_queries[:divisible_batch_size]
            all_responses = all_responses[:divisible_batch_size]
            all_loss_mask = all_loss_mask[:divisible_batch_size]
            all_queries_responses = all_queries_responses[:divisible_batch_size]
            batch_size = divisible_batch_size

        # Step 3: Calculate training dimensions
        num_minibatches = batch_size // self.config.train.local_mini_batch_size
        samples_per_minibatch = self.config.train.local_mini_batch_size
        samples_per_microbatch = self.config.train.per_device_train_batch_size
        num_microbatches = samples_per_minibatch // samples_per_microbatch

        # Step 4: Initialize stats tracking
        stats_shape = (num_minibatches, num_microbatches)
        loss_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
        accuracy_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
        kl_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
        total_loss_stats = torch.zeros(stats_shape, device=self.policy_engine.device)
        local_metrics = torch.zeros((6,), device=self.policy_engine.device)

        # Step 5: Training loops
        with self.timing.timeit("train"):
            all_indices = np.random.permutation(batch_size)

            # Process each minibatch
            for minibatch_idx in range(num_minibatches):
                # Get indices for this minibatch
                start_idx = minibatch_idx * samples_per_minibatch
                end_idx = start_idx + samples_per_minibatch
                minibatch_indices = all_indices[start_idx:end_idx]

                # Clear memory between minibatches
                torch.cuda.empty_cache()

                # Process each microbatch within the minibatch
                for microbatch_idx in range(num_microbatches):
                    # Get indices for this microbatch
                    micro_start = microbatch_idx * samples_per_microbatch
                    micro_end = micro_start + samples_per_microbatch
                    microbatch_indices = minibatch_indices[micro_start:micro_end]

                    # Extract data for this microbatch
                    mb_queries = all_queries[microbatch_indices]
                    mb_responses = all_responses[microbatch_indices]
                    mb_loss_mask = all_loss_mask[microbatch_indices]
                    mb_queries_responses = all_queries_responses[microbatch_indices]

                    # Create attention mask
                    attention_mask = mb_queries_responses != self.tokenizer.pad_token_id
                    position_ids = attention_mask.cumsum(1) - attention_mask.long()
                    input_ids = torch.masked_fill(mb_queries_responses, ~attention_mask, 0)  # TODO: do we need this?

                    # Forward pass through policy model
                    policy_outputs = self.policy_engine(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        return_dict=True,
                    )

                    # Reference model for KL divergence
                    with torch.no_grad():
                        if self.config.lora.enabled:
                            # If LoRA is enabled, use policy model with adapters disabled as reference
                            self.policy_engine.eval()
                            with self.policy_engine.disable_adapter():
                                ref_outputs = self.policy_engine(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    position_ids=position_ids,
                                    return_dict=True,
                                )
                            self.policy_engine.train()
                        else:
                            # Otherwise use separate reference model
                            ref_outputs = self.ref_policy(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                return_dict=True,
                            )

                    # For training on all tokens (observation + action)
                    logits = policy_outputs.logits[:, :-1]
                    targets = mb_queries_responses[:, 1:]
                    targets[targets == self.tokenizer.pad_token_id] = -100
                    full_mask = (targets != -100).float()

                    # ------------------------------------
                    # Determine the mask for loss calculation
                    # ------------------------------------
                    if not self.config.train.world_model_in_loss:
                        # Train only on action tokens
                        loss_mask_for_training = torch.zeros_like(targets, dtype=torch.float, device=targets.device)
                        # Action tokens start after the observation sequence in the 'targets' tensor
                        action_start_index_in_targets = context_length - 1

                        # Length of the action part potentially present in the targets tensor
                        target_action_length = targets.shape[1] - action_start_index_in_targets

                        # Length of the mask provided (aligned with original action sequence length)
                        provided_mask_length = mb_loss_mask.shape[1]

                        # Use the minimum length to avoid indexing errors if lengths differ (e.g., due to model max length)
                        effective_mask_length = min(target_action_length, provided_mask_length)

                        if action_start_index_in_targets >= 0 and effective_mask_length > 0:
                            # Apply the action mask to the corresponding part of the training mask
                            loss_mask_for_training[
                                :,
                                action_start_index_in_targets : action_start_index_in_targets + effective_mask_length,
                            ] = mb_loss_mask[:, :effective_mask_length]
                        else:
                            # Handle edge cases: zero context or zero effective length
                            log.info(
                                f"Rank {self.rank} Warning: Could not apply action-only mask. context_length={context_length}, effective_mask_length={effective_mask_length}"
                            )
                            # loss_mask_for_training remains all zeros, loss will be 0

                    else:
                        # Train on the full sequence (observation + action)
                        loss_mask_for_training = full_mask
                    # ------------------------------------

                    # Calculate cross-entropy loss (unreduced)
                    ce_loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
                    )

                    # Apply the chosen mask and reduce the loss
                    loss_mask_sum = loss_mask_for_training.sum()
                    loss = (ce_loss * loss_mask_for_training.view(-1)).sum() / loss_mask_sum.clamp(
                        min=1e-8
                    )  # Avoid division by zero

                    # Calculate accuracy on *all* valid tokens (using full_mask)
                    with torch.no_grad():
                        predictions = logits.argmax(dim=-1)
                        accuracy = (predictions == targets).float() * full_mask
                        accuracy = accuracy.sum() / full_mask.sum()

                    # NOTE: the code below computes the average (across batch and time) of token-wise kl divergences,
                    # including both prompt and response tokens.

                    # TODO: change to expected conditional KL (average over batch, sum token-wise KL over time, actions only)?

                    # KL divergence
                    ref_logits = ref_outputs.logits[:, :-1]

                    # Calculate log probabilities
                    log_probs = F.log_softmax(logits, dim=-1)
                    ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                    # Calculate KL divergence: KL(p||q) = p * (log(p) - log(q))
                    probs = torch.exp(log_probs)
                    kl = probs * (log_probs - ref_log_probs)
                    kl = kl.sum(dim=-1)  # Sum over vocabulary dimension

                    # Apply mask and get mean KL over *all* valid tokens (using full_mask)
                    # Now kl and full_mask are compatible: (batch_size, seq_len - 1)
                    kl_mask_sum = full_mask.sum()
                    masked_kl = (kl * full_mask).sum() / kl_mask_sum.clamp(min=1e-8)

                    # Add KL term to loss
                    kl_weight = self.config.train.beta if hasattr(self.config.train, "beta") else 0.0

                    # For debugging, only print this occasionally
                    if microbatch_idx == 0 and minibatch_idx % 5 == 0:
                        log.info(f"KL weight: {kl_weight}")

                    # For debugging, only print this occasionally
                    if microbatch_idx == 0 and minibatch_idx % 5 == 0:
                        log.info(f"KL weight: {kl_weight}")

                    total_loss = loss + kl_weight * masked_kl

                    # Store metrics
                    loss_stats[minibatch_idx, microbatch_idx] = loss
                    accuracy_stats[minibatch_idx, microbatch_idx] = accuracy
                    kl_stats[minibatch_idx, microbatch_idx] = masked_kl
                    total_loss_stats[minibatch_idx, microbatch_idx] = total_loss

                    # Backward pass
                    self.policy_engine.backward(total_loss)

                # After processing all microbatches, apply the accumulated gradients
                self.policy_engine.step()

                # Increment global step after each minibatch
                self.global_step += 1

                # End of minibatch cleanup
                del minibatch_indices
                torch.cuda.empty_cache()

            # End of epoch cleanup
            gc.collect()
            torch.cuda.empty_cache()

        # Compute and gather metrics
        with torch.no_grad():
            local_metrics[0] = loss_stats.mean()
            local_metrics[1] = accuracy_stats.mean()
            local_metrics[2] = self.policy_optimizer.param_groups[0]["lr"]
            local_metrics[3] = total_loss_stats.mean()
            local_metrics[4] = kl_stats.mean()

            local_metrics /= dist.get_world_size()
            dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM)
            global_metrics = local_metrics.tolist()

            metrics = {
                "loss/sft_loss": global_metrics[0],
                "train/accuracy": global_metrics[1],
                "train/learning_rate": global_metrics[2],
                "loss/total_loss": global_metrics[3],
                "loss/kl_divergence": global_metrics[4],
                "train/grad_step": self.global_step,
            }

            if self.rank == 0:
                print_rich_single_line_metrics(metrics)

        # Final cleanup
        with self.timing.timeit("final_cleanup"):
            del (
                mb_queries,
                mb_responses,
                mb_queries_responses,
                mb_loss_mask,
                logits,
                targets,
                loss,
                predictions,
                accuracy,
                total_loss,
                ref_outputs,
                full_mask,
                input_ids,
                attention_mask,
                position_ids,
                policy_outputs,
                ref_logits,
                log_probs,
                ref_log_probs,
                probs,
                kl,
                masked_kl,
                microbatch_indices,
                global_metrics,
                all_queries,
                all_responses,
                all_loss_mask,
                all_queries_responses,
                loss_stats,
                accuracy_stats,
                kl_stats,
                total_loss_stats,
                local_metrics,
            )
            gc.collect()
            torch.cuda.empty_cache()

        # Print timing information after training
        if self.rank == 0:
            log.info(f"\nTiming information for step {self.global_step}:")
            log.info(self.timing.tree_str())

        return metrics

    def _preprocess_data(self, data):
        """Convert list of [observation_ids, action_ids] pairs into tensors for training."""
        device = self.policy_engine.device

        log.info(f"Length of data: {len(data)}")

        # Get model's max sequence length
        max_model_length = self._get_model_max_length()

        # Calculate maximum lengths across the dataset
        max_obs_length = max([len(item[0]) for item in data])
        max_act_length = max([len(item[1]) for item in data])

        # Ensure we don't exceed model's context window
        if max_obs_length + max_act_length > max_model_length:
            max_obs_length = max(1, max_model_length - max_act_length)

        # For Flash Attention, sequence lengths are often more efficient when padded to multiple of 8
        # This can avoid some CUDA errors with position indexing and improve performance
        def pad_to_multiple_of_8(length):
            return ((length + 7) // 8) * 8

        # # Pad sequence lengths for better alignment
        # original_max_obs_length = max_obs_length
        # original_max_act_length = max_act_length

        if max_obs_length % 8 != 0:
            max_obs_length = pad_to_multiple_of_8(max_obs_length)

        if max_act_length % 8 != 0:
            max_act_length = pad_to_multiple_of_8(max_act_length)

        # Process data in batches to reduce peak memory usage
        batch_size = 64  # Process this many examples at a time
        all_queries = []
        all_responses = []
        all_loss_masks = []

        for i in range(0, len(data), batch_size):
            batch_data = data[i : i + batch_size]
            batch_queries = []
            batch_responses = []
            batch_loss_masks = []

            for obs, act in batch_data:
                # Ensure we're not getting empty sequences
                assert len(obs) > 0, "Got empty observation sequence"
                assert len(act) > 0, "Got empty action sequence"

                # Truncate observation if too long (from the left/beginning)
                if len(obs) > max_obs_length:
                    obs = obs[-max_obs_length:]

                # Truncate action if too long (from the right/end to preserve beginning)
                if len(act) > max_act_length:
                    act = act[:max_act_length]

                # Pad observations and actions
                obs_padded = torch.tensor(
                    [self.tokenizer.pad_token_id] * (max_obs_length - len(obs)) + obs, device=device, dtype=torch.long
                ).unsqueeze(0)

                act_padded = torch.tensor(
                    list(act) + [self.tokenizer.pad_token_id] * (max_act_length - len(act)),
                    device=device,
                    dtype=torch.long,
                ).unsqueeze(0)

                loss_mask = torch.tensor(
                    [1.0] * len(act) + [0.0] * (max_act_length - len(act)), device=device, dtype=torch.float
                ).unsqueeze(0)

                batch_queries.append(obs_padded)
                batch_responses.append(act_padded)
                batch_loss_masks.append(loss_mask)

            # Concatenate batch tensors
            batch_queries = torch.cat(batch_queries, dim=0)
            batch_responses = torch.cat(batch_responses, dim=0)
            batch_loss_masks = torch.cat(batch_loss_masks, dim=0)

            # Add to result lists
            all_queries.append(batch_queries)
            all_responses.append(batch_responses)
            all_loss_masks.append(batch_loss_masks)

            # Clean up intermediate batch tensors
            del batch_data, batch_queries, batch_responses, batch_loss_masks
            torch.cuda.empty_cache()

        # Final concatenation of all batches
        queries = torch.cat(all_queries, dim=0)
        responses = torch.cat(all_responses, dim=0)
        loss_masks = torch.cat(all_loss_masks, dim=0)

        # Clean up intermediate lists
        del all_queries, all_responses, all_loss_masks
        torch.cuda.empty_cache()

        return queries, responses, loss_masks

    def _check_trajectory_success(self, trajectory, threshold=0.8, str_mode=False):
        """
        Check if a trajectory is successful based on rewards and completion.
        For STR mode, also checks reasoning quality.

        Args:
            trajectory: List of (obs, action, reward, truncated, done, logprob) tuples
            threshold: Success threshold (fraction of max possible reward or reasoning quality)
            str_mode: Whether to use STR-style reasoning quality checks

        Returns:
            bool: Whether the trajectory is considered successful
        """
        if not trajectory:
            return False

        # Get total reward excluding final step (which is padding)
        total_reward = sum(reward for _, _, reward, _, _, _ in trajectory[:-1])
        max_possible_reward = self.config.collection.get("max_possible_reward", 1.0)
        reward_success = total_reward >= (threshold * max_possible_reward)

        log.info("Reward success: ", total_reward, threshold * max_possible_reward, reward_success)

        return reward_success
