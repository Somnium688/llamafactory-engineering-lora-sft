import json
from pathlib import Path


OLD_DATA_DIR = Path(r"C:\Users\Dream\Desktop\llm_lora_finetune_project\data")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_SOURCE = OLD_DATA_DIR / "train.jsonl"
EVAL_SOURCE = OLD_DATA_DIR / "eval.jsonl"

TRAIN_TARGET = DATA_DIR / "engineering_train.json"
EVAL_TARGET = DATA_DIR / "engineering_eval.json"
EVAL_KEYWORDS_TARGET = DATA_DIR / "engineering_eval_with_keywords.json"


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {exc}") from exc
    return records


def to_llamafactory_record(record: dict, keep_keywords: bool = False) -> dict:
    converted = {
        "instruction": record.get("instruction", ""),
        "input": record.get("input", ""),
        "output": record.get("output", ""),
    }
    if keep_keywords and "keywords" in record:
        converted["keywords"] = record["keywords"]
    return converted


def write_json_array(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")


def convert() -> None:
    train_records = read_jsonl(TRAIN_SOURCE)
    eval_records = read_jsonl(EVAL_SOURCE)

    train_output = [to_llamafactory_record(record) for record in train_records]
    eval_output = [to_llamafactory_record(record) for record in eval_records]
    eval_with_keywords_output = [
        to_llamafactory_record(record, keep_keywords=True) for record in eval_records
    ]

    write_json_array(TRAIN_TARGET, train_output)
    write_json_array(EVAL_TARGET, eval_output)
    write_json_array(EVAL_KEYWORDS_TARGET, eval_with_keywords_output)

    print(f"Wrote {len(train_output)} records to {TRAIN_TARGET}")
    print(f"Wrote {len(eval_output)} records to {EVAL_TARGET}")
    print(f"Wrote {len(eval_with_keywords_output)} records to {EVAL_KEYWORDS_TARGET}")


if __name__ == "__main__":
    convert()
