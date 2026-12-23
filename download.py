from pathlib import Path
from urllib.request import urlopen

REVISION = "1347d27bbeef34551cee8e9ac4983541487af2f4"
ROOT = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REVISION}/homeworks/hw03_lora_tools"
FILES = ["score.py", "data/train.jsonl", "data/dev.jsonl", "data/test_inputs.jsonl"]


def download() -> None:
    for name in FILES:
        path = Path(name)
        if not path.is_file():
            path.parent.mkdir(exist_ok=True, parents=True)
            with urlopen(f"{ROOT}/{name}", timeout=90) as response:
                path.write_bytes(response.read())


if __name__ == "__main__":
    download()
