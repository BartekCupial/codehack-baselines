def get_train_ds_config(config):
    return {
        # with no accumulation turn this off
        "train_micro_batch_size_per_gpu": config.train.local_mini_batch_size,
        "train_batch_size": config.train.mini_batch_size,  # total aggregated batch size
        # NOTE: this seems to give errors, see https://github.com/allenai/open-instruct/pull/520
        # deepspeed automatically infers the gradient_accumulation steps, see: https://www.deepspeed.ai/docs/config-json/
        "steps_per_print": 100,
        "zero_optimization": {
            "stage": config.train.deepspeed_stage,  # e.g. 2 or 3
            "offload_param": {"device": "cpu" if config.train.offload_param else "none"},
            "offload_optimizer": {
                "device": "cpu" if config.train.offload_optimizer else "none",
                "pin_memory": True,
            },
            "sub_group_size": "auto",
            "stage3_prefetch_bucket_size": 0,
            "stage3_max_live_parameters": 0,
            "stage3_max_reuse_distance": 0,
            "stage3_param_persistence_threshold": "auto",
            "reduce_bucket_size": "auto",
            "contiguous_gradients": True,  # Copies the gradients to a contiguous buffer as they are produced. Avoids memory fragmentation during backward pass.
        },
        "bf16": {
            "enabled": config.train.train_bf16,
        },
        "activation_checkpointing": {
            "partition_activations": True,
            "cpu_checkpointing": True,
            "contiguous_memory_optimization": True,
        },
        "gradient_clipping": config.train.grad_clipping_norm,
        "data_types": {"grad_accum_dtype": config.train.grad_accum_dtype},
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
    }


def get_eval_ds_config(config):
    return {
        "train_micro_batch_size_per_gpu": config.train.local_mini_batch_size,
        "train_batch_size": config.train.mini_batch_size,  # total aggregated batch size
        "steps_per_print": 100,
        "zero_optimization": {
            "stage": config.train.deepspeed_stage,
            "stage3_param_persistence_threshold": "auto",
            "offload_param": {
                "device": "cpu" if config.train.offload_param else "none",
                "pin_memory": True,
            },
        },
        "bf16": {
            "enabled": config.train.eval_bf16,
        },
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
    }
