import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_and_merge_policy_adapter(
    base_model_path, adapter_model_path, output_path, lora_config=None, device="auto", dtype=torch.float16
):
    """
    Load a policy adapter saved with DeepSpeed and merge it with a base model.

    Args:
        base_model_path: Path to the base model folder
        adapter_model_path: Path to the adapter folder (saved with policy_engine.module.save_pretrained)
        output_path: Path where to save the merged model
        lora_config: Optional LoraConfig object if needed for loading
        device: Device to load the model on ('cpu', 'cuda', 'auto')
        dtype: Data type for model weights
    """
    print(f"Loading base model from {base_model_path}")

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=device, trust_remote_code=True
    )

    print(f"Checking adapter path: {adapter_model_path}")

    # Check what files exist in the adapter directory
    adapter_files = os.listdir(adapter_model_path)
    print(f"Files in adapter directory: {adapter_files}")

    # Determine the loading method based on the files present
    adapter_config_path = os.path.join(adapter_model_path, "adapter_config.json")
    has_adapter_config = os.path.exists(adapter_config_path)

    if has_adapter_config:
        print("Found adapter_config.json, loading as PEFT adapter")
        # Load as a standard PEFT adapter
        model = PeftModel.from_pretrained(base_model, adapter_model_path, adapter_name="policy_adapter")
        model.set_adapter("policy_adapter")
    else:
        print("No adapter_config.json found, checking for other model files")

        # Check if this is a complete model save rather than just an adapter
        model_files = [f for f in adapter_files if "model" in f and (".bin" in f or ".safetensors" in f)]

        if model_files:
            print(f"Found model files: {model_files}. Loading as complete model.")
            # This might be a complete model save rather than just adapter weights
            merged_model = AutoModelForCausalLM.from_pretrained(
                adapter_model_path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=device, trust_remote_code=True
            )

            print(f"Saving loaded model to {output_path}")
            merged_model.save_pretrained(output_path)

            # Save tokenizer if it exists
            if os.path.exists(os.path.join(adapter_model_path, "tokenizer.json")) or os.path.exists(
                os.path.join(adapter_model_path, "tokenizer_config.json")
            ):
                print("Saving tokenizer")
                tokenizer = AutoTokenizer.from_pretrained(adapter_model_path)
                tokenizer.save_pretrained(output_path)

            print("Model loading and saving completed!")
            return merged_model

        elif lora_config is not None:
            print("Using provided LoRA config to load adapter weights")
            # If we have a LoRA config, we can try to load the adapter weights directly
            policy_model = get_peft_model(base_model, lora_config, adapter_name="policy_adapter")

            # Try to load state dict directly
            adapter_state_dict_path = os.path.join(adapter_model_path, "pytorch_model.bin")
            if os.path.exists(adapter_state_dict_path):
                print(f"Loading adapter state dict from {adapter_state_dict_path}")
                state_dict = torch.load(adapter_state_dict_path, map_location="cpu")
                policy_model.load_state_dict(state_dict, strict=False)
            else:
                print(f"WARNING: Could not find adapter state dict at {adapter_state_dict_path}")

            model = policy_model
        else:
            raise ValueError(
                f"Could not determine how to load adapter from {adapter_model_path}. "
                "No adapter_config.json found and no LoRA config provided."
            )

    print("Merging adapter with base model...")

    # Merge adapter weights with base model
    try:
        merged_model = model.merge_and_unload()
        print("Successfully merged adapter with base model")
    except Exception as e:
        print(f"Error during merging: {e}")
        print("Falling back to using the model without merging")
        merged_model = model

    print(f"Saving merged model to {output_path}")

    # Save the merged model
    merged_model.save_pretrained(output_path)

    # Save the tokenizer if it exists in the base model path
    if os.path.exists(os.path.join(base_model_path, "tokenizer.json")) or os.path.exists(
        os.path.join(base_model_path, "tokenizer_config.json")
    ):
        print("Saving tokenizer from base model")
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        tokenizer.save_pretrained(output_path)

    print("Process completed successfully!")
    return merged_model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load and merge policy adapter with base model")
    parser.add_argument("--base-model", type=str, required=True, help="Path to base model")
    parser.add_argument("--adapter", type=str, required=True, help="Path to adapter model")
    parser.add_argument("--output", type=str, required=True, help="Output path for merged model")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (cpu, cuda, auto)")
    parser.add_argument("--dtype", type=str, default="float16", help="Data type (float16, float32)")

    # Optional LoRA config parameters
    parser.add_argument("--use-lora-config", action="store_true", help="Use custom LoRA config")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA r parameter")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha parameter")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout parameter")
    parser.add_argument("--lora-task-type", type=str, default="CAUSAL_LM", help="LoRA task type")
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
        help="LoRA target modules",
    )
    parser.add_argument("--use-rslora", action="store_true", help="Use rank-stabilized LoRA")

    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    lora_config = None
    if args.use_lora_config:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=args.lora_task_type,
            target_modules=args.lora_target_modules,
            use_rslora=args.use_rslora,
        )

    load_and_merge_policy_adapter(args.base_model, args.adapter, args.output, lora_config, args.device, dtype)
