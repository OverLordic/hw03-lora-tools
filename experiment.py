from __future__ import annotations
import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

from download import download
from tools_data import SEED, Row, read_rows, write_rows
from train import CONFIGS

RUNS = Path("runs")
DEV = Path("data/dev.jsonl")
TEST = Path("data/test_inputs.jsonl")
FIELDS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
TRAIN_SIZE = 1000


def run(*args: object) -> None:
    subprocess.run([sys.executable, *map(str, args)], check=True)


def infer(adapter: str | Path, source: Path, target: Path, shots: int = 0) -> None:
    run("predict.py", "--adapter", adapter, "--input", source, "--output", target, "--shots", shots)


def evaluate(name: str, folder: Path, training: Row | None = None) -> Row:
    from score import score

    gold = read_rows(DEV)
    predictions = read_rows(folder / "dev.jsonl")
    metrics = score(predictions, gold)
    references = {row["id"]: row for row in gold}
    answers = {row["id"]: row["calls"] for row in predictions}
    errors = [
        {"id": row["id"], "reason": row["reason"], "query": references[row["id"]]["query"],
         "expected": references[row["id"]]["answers"], "got": answers.get(row["id"])}
        for row in metrics["details"] if not row["correct"]
    ]
    write_rows(folder / "errors.jsonl", errors)

    result = {
        "name": name, "trainable_params": 0, "train_minutes": 0, "peak_memory_gb": "",
        **(training or {}),
        "dev_accuracy": metrics["accuracy"], "name_accuracy": metrics["name_accuracy"],
        "valid_share": metrics["valid_share"],
        "positive_accuracy": metrics["by_group"]["с инструментом"][0],
        "negative_accuracy": metrics["by_group"]["без инструмента"][0],
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def stage(name: str, micro_batch: int) -> Row:
    folder = RUNS / name
    folder.mkdir(exist_ok=True, parents=True)
    training, adapter = None, "none"
    if name in CONFIGS:
        run("train.py", "--config", name, "--limit", TRAIN_SIZE, "--output", folder,
            "--micro-batch", micro_batch)
        training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        adapter = folder / "adapter"

    infer(adapter, DEV, folder / "dev.jsonl", 3 if name == "three_shot" else 0)
    return evaluate(name, folder, training)


def write_csv(results: list[Row]) -> None:
    with Path("experiments.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "dev_accuracy": round(row["dev_accuracy"], 6)} for row in results)


def test_results(adapter: Path) -> None:
    from score import norm_calls

    paths = [("none", Path("test_answers_base.jsonl")), (adapter, Path("test_answers.jsonl"))]
    metrics = {}
    for model, path in paths:
        infer(model, TEST, path)
        outputs = read_rows(path)
        metrics[path.stem] = sum(norm_calls(row["calls"]) is not None for row in outputs) / len(outputs)

    saved = {row["id"]: norm_calls(row["calls"]) for row in read_rows(Path("test_answers.jsonl"))}
    sample = random.Random(SEED).sample(read_rows(TEST), 30)
    write_rows(RUNS / "sample.jsonl", sample)
    infer(adapter, RUNS / "sample.jsonl", RUNS / "repeat.jsonl")
    repeat = read_rows(RUNS / "repeat.jsonl")
    matches = sum(
        saved[row["id"]] is not None and norm_calls(row["calls"]) == saved[row["id"]]
        for row in repeat
    )
    metrics["repeat"] = matches / len(sample)
    (RUNS / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def pipeline(micro_batch: int) -> None:
    download()
    results = []
    for name in ["zero_shot", "three_shot", *CONFIGS]:
        results.append(stage(name, micro_batch))
        write_csv(results)

    winner = max(results[2:], key=lambda row: row["dev_accuracy"])
    test_results(RUNS / winner["name"] / "adapter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro-batch", type=int, choices=[1, 2, 4, 8, 16], default=2)
    args = parser.parse_args()
    pipeline(args.micro_batch)
