from __future__ import annotations
from typing import Any
import torch

MODEL_ID = "Qwen/Qwen3.5-0.8B"
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(training: bool = False, quantized: bool = False) -> Any:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    options = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map={"": 0},
        dtype=torch.float32 if training and not quantized else torch.float16,
        **options,
    )


def add_adapter(model: Any, rank: int, alpha: int, attention: bool, quantized: bool) -> Any:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank, lora_alpha=alpha,
        target_modules=ATTENTION if attention else "all-linear",
        lora_dropout=0.05, bias="none",
    )
    return get_peft_model(model, config)


def pad_left(rows: list[list[int]], value: int, device: str) -> torch.Tensor:
    width = max(map(len, rows))
    padded = [[value] * (width - len(row)) + row for row in rows]
    return torch.tensor(padded, dtype=torch.long, device=device)
