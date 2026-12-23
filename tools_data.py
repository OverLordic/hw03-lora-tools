from __future__ import annotations
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]
SEED = 42
SYSTEM = (
    "Choose the listed tools needed for the request. Return only a JSON array of calls, "
    'each with "name" and an "arguments" object. Preserve argument types. '
    "Include only arguments requested or required. Repeat a call for different inputs. "
    "If no tool fits, return []. Do not answer the question yourself."
)


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        file.writelines(compact(row) + "\n" for row in rows)
    temp.replace(path)


def remove_targets(row: Row) -> Row:
    targets = {call["name"] for call in row["answers"]}
    remaining = [tool for tool in row["tools"] if tool["name"] not in targets]
    return {**row, "id": row["id"] + "_neg", "tools": remaining, "answers": []}


def training_rows(rows: list[Row], limit: int, seed: int = SEED) -> list[Row]:
    rng = random.Random(seed)
    positives = rng.sample(rows, limit)
    candidates = [row for row in map(remove_targets, positives) if row["tools"]]
    result = positives + rng.sample(candidates, limit // 4)
    rng.shuffle(result)
    return result


def demonstrations(rows: list[Row]) -> list[Row]:
    by_id = {row["id"]: row for row in rows}
    return [by_id["tr_0134"], by_id["tr_0186"], remove_targets(by_id["tr_0008"])]


def request(row: Row) -> dict[str, str]:
    return {"role": "user", "content": f"Tools: {compact(row['tools'])}\nRequest: {row['query']}"}


def prompt_ids(tokenizer: Any, row: Row, examples: Sequence[Row] = ()) -> list[int]:
    messages = [{"role": "system", "content": SYSTEM}]
    for demo in examples:
        messages.extend([request(demo), {"role": "assistant", "content": compact(demo["answers"])}])
    messages.append(request(row))
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def parse_calls(text: str) -> list[Row] | None:
    try:
        calls = json.loads(text)
        compact(calls)
    except (ValueError, RecursionError):
        return None
    if not isinstance(calls, list):
        return None
    for call in calls:
        if (not isinstance(call, dict) or not isinstance(call.get("name"), str)
            or not isinstance(call.get("arguments", {}), dict)):
            return None
    return [{"name": call["name"], "arguments": call.get("arguments", {})} for call in calls]

