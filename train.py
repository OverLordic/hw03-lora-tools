from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
from typing import Any
import torch
from torch.nn.functional import cross_entropy

from modeling import add_adapter, load_model, load_tokenizer, pad_left
from tools_data import SEED, Row, compact, prompt_ids, read_rows, training_rows


CONFIGS = {
    "lora8_attn": {"rank": 8, "alpha": 16, "attention": True, "quantized": False},
    "lora16_attn": {"rank": 16, "alpha": 32, "attention": True, "quantized": False},
    "lora16_all": {"rank": 16, "alpha": 32, "attention": False, "quantized": False},
    "qlora16_all": {"rank": 16, "alpha": 32, "attention": False, "quantized": True},
}
Example = tuple[list[int], list[int]]
LR = 2e-4
BATCH = 16


def encode(tokenizer: Any, row: Row) -> Example:
    prompt = prompt_ids(tokenizer, row)
    answer = tokenizer.encode(compact(row["answers"]), add_special_tokens=False)
    return prompt + answer, [*answer, tokenizer.eos_token_id]


def batch_loss(model: Any, batch: list[Example], pad_id: int, device: str) -> torch.Tensor:
    inputs = pad_left([item[0] for item in batch], pad_id, device)
    labels = pad_left([item[1] for item in batch], -100, device)
    logits = model(
        input_ids=inputs, attention_mask=inputs.ne(pad_id).long(),
        logits_to_keep=labels.size(1), use_cache=False,
    ).logits
    return cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum")


def train_epoch(model: Any, examples: list[Example], pad_id: int, micro_batch: int) -> tuple[int, int]:
    from transformers import get_cosine_schedule_with_warmup

    ordered = sorted(examples, key=lambda x: len(x[0]))
    groups = [ordered[i : i + BATCH] for i in range(0, len(ordered), BATCH)]
    random.Random(SEED).shuffle(groups)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, len(groups) // 20), len(groups))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    model.train()
    skipped = 0

    for group in groups:
        optimizer.zero_grad(set_to_none=True)
        tokens = sum(len(target) for _, target in group)

        for start in range(0, len(group), micro_batch):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = batch_loss(model, group[start:start + micro_batch], pad_id, "cuda") / tokens
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < scale:
            skipped += 1
        else:
            schedule.step()
    return len(groups) - skipped, skipped


def train(name: str, limit: int, output: Path, micro_batch: int) -> None:
    from transformers import set_seed

    config = CONFIGS[name]
    set_seed(SEED)
    rows = training_rows(read_rows(Path("data/train.jsonl")), limit)
    tokenizer = load_tokenizer()
    examples = [encode(tokenizer, row) for row in rows]
    model = add_adapter(load_model(training=True, quantized=config["quantized"]), **config)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps, skipped = train_epoch(model, examples, tokenizer.pad_token_id, micro_batch)
    torch.cuda.synchronize()

    metrics = {
        "config": name, **config,
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "seed": SEED, "trainable_params": count,
        "train_minutes": round((time.perf_counter() - start) / 60, 3),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "positive": limit, "negative": len(rows) - limit,
        "steps": steps, "skipped": skipped,
        "micro_batch": micro_batch, "batch": BATCH, "learning_rate": LR,
    }

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output / "adapter", save_embedding_layers=False)
    (output / "training.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("runs/final"))
    parser.add_argument("--micro-batch", type=int, choices=[1, 2, 4, 8, 16], default=2)
    args = parser.parse_args()
    train(args.config, args.limit, args.output, args.micro_batch)


if __name__ == "__main__":
    main()
