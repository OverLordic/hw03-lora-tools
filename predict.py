from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import torch

from modeling import load_model, load_tokenizer, pad_left
from tools_data import Row, demonstrations, parse_calls, prompt_ids, read_rows, write_rows


@torch.inference_mode()
def generate_batch(model: Any, tokenizer: Any, prompts: list[list[int]]) -> list[str]:
    input_ids = pad_left(prompts, tokenizer.pad_token_id, model.device)
    generated = model.generate(
        input_ids=input_ids,
        attention_mask=input_ids.ne(tokenizer.pad_token_id).long(),
        max_new_tokens=256, do_sample=False, num_beams=1, use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(generated[:, input_ids.size(1):], skip_special_tokens=True)


def predict(model: Any, tokenizer: Any, rows: list[Row], examples: list[Row], batch_size: int) -> list[Row]:
    prompts = [prompt_ids(tokenizer, row, examples) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    outputs: list[Row] = [{"id": row["id"], "calls": None} for row in rows]

    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        texts = generate_batch(model, tokenizer, [prompts[i] for i in indices])
        for position, i in enumerate(indices):
            outputs[i]["calls"] = parse_calls(texts[position])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.input.resolve() == args.output.resolve():
        parser.error("Некорректный размер батча или совпадающие пути входного и выходного файлов")
    rows = read_rows(args.input)
    examples = demonstrations(read_rows(Path("data/train.jsonl"))) if args.shots else []
    tokenizer = load_tokenizer()
    model = load_model()
    if args.adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    write_rows(args.output, predict(model, tokenizer, rows, examples, args.batch_size))


if __name__ == "__main__":
    main()
