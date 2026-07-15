"""Convert legacy JSONL instruction data to the project's JSON datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_TRAIN_SOURCE = Path("data/raw/train.jsonl")
DEFAULT_EVAL_SOURCE = Path("data/raw/eval.jsonl")
DEFAULT_OUTPUT_DIR = Path("data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert train/eval JSONL files to LLaMA-Factory JSON arrays.",
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=DEFAULT_TRAIN_SOURCE,
        help=f"Training JSONL source (default: {DEFAULT_TRAIN_SOURCE.as_posix()}).",
    )
    parser.add_argument(
        "--eval-source",
        type=Path,
        default=DEFAULT_EVAL_SOURCE,
        help=f"Evaluation JSONL source (default: {DEFAULT_EVAL_SOURCE.as_posix()}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR.as_posix()}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing target files. Disabled by default.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"input JSONL file does not exist: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path} at line {line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"record in {path} at line {line_no} must be a JSON object")
            for required_field in ("instruction", "output"):
                if required_field not in record:
                    raise ValueError(
                        f"record in {path} at line {line_no} is missing required field: {required_field}"
                    )
                if not isinstance(record[required_field], str):
                    raise ValueError(
                        f"field {required_field!r} in {path} at line {line_no} must be a string"
                    )
            if "input" in record and record["input"] is not None and not isinstance(record["input"], str):
                raise ValueError(f"field 'input' in {path} at line {line_no} must be a string when present")
            records.append(record)
    return records


def to_llamafactory_record(record: dict[str, Any], *, keep_keywords: bool = False) -> dict[str, Any]:
    converted: dict[str, Any] = {
        "instruction": record["instruction"],
        "input": record.get("input") or "",
        "output": record["output"],
    }
    if keep_keywords and "keywords" in record:
        converted["keywords"] = record["keywords"]
    return converted


def dataset_statistics(records: list[dict[str, Any]]) -> dict[str, int]:
    keys = [(record["instruction"], record.get("input") or "") for record in records]
    duplicate_rows = sum(count - 1 for count in Counter(keys).values() if count > 1)
    return {
        "samples": len(records),
        "empty_instruction": sum(not record["instruction"].strip() for record in records),
        "empty_output": sum(not record["output"].strip() for record in records),
        "duplicate_instruction_input": duplicate_rows,
    }


def write_json_array(path: Path, records: list[dict[str, Any]]) -> str:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(args: argparse.Namespace) -> None:
    train_source = args.train_source
    eval_source = args.eval_source
    output_dir = args.output_dir
    targets = {
        "train": output_dir / "engineering_train.json",
        "eval": output_dir / "engineering_eval.json",
        "eval_with_keywords": output_dir / "engineering_eval_with_keywords.json",
    }

    missing_inputs = [path for path in (train_source, eval_source) if not path.is_file()]
    if missing_inputs:
        missing_list = ", ".join(str(path) for path in missing_inputs)
        raise FileNotFoundError(f"input JSONL file(s) do not exist: {missing_list}")

    existing_targets = [path for path in targets.values() if path.exists()]
    if existing_targets and not args.force:
        existing_list = ", ".join(str(path) for path in existing_targets)
        raise FileExistsError(
            f"target file(s) already exist: {existing_list}. Re-run with --force only if overwrite is intended."
        )

    train_records = read_jsonl(train_source)
    eval_records = read_jsonl(eval_source)
    train_output = [to_llamafactory_record(record) for record in train_records]
    eval_output = [to_llamafactory_record(record) for record in eval_records]
    eval_with_keywords_output = [
        to_llamafactory_record(record, keep_keywords=True) for record in eval_records
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        "train": write_json_array(targets["train"], train_output),
        "eval": write_json_array(targets["eval"], eval_output),
        "eval_with_keywords": write_json_array(targets["eval_with_keywords"], eval_with_keywords_output),
    }

    print("Conversion statistics:")
    for name, records in (("train", train_output), ("eval", eval_output)):
        stats = dataset_statistics(records)
        print(
            f"  {name}: samples={stats['samples']}, "
            f"empty_instruction={stats['empty_instruction']}, "
            f"empty_output={stats['empty_output']}, "
            f"duplicate_instruction_input={stats['duplicate_instruction_input']}"
        )
    print("Output files:")
    for name, path in targets.items():
        print(f"  {name}: {path} (sha256={hashes[name]})")


def main() -> int:
    args = parse_args()
    try:
        convert(args)
    except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
