import json
from pathlib import Path

HERE = Path(__file__).parent


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines()]


def save(name: str, text: str) -> None:
    path = HERE / "results" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
