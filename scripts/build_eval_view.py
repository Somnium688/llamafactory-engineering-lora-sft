#!/usr/bin/env python3
"""Build the Alpaca-compatible V2 inference view and its manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"{path} 必须是 JSON object array")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_manifest(
    records: list[dict[str, Any]], source: Path, output: Path, train_file: Path
) -> dict[str, Any]:
    return {
        "dataset_name": "engineering_test_v2",
        "version": "2.0.2",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_count": len(records),
        "domain_distribution": dict(sorted(Counter(item["domain"] for item in records).items())),
        "task_type_distribution": dict(sorted(Counter(item["task_type"] for item in records).items())),
        "difficulty_distribution": dict(sorted(Counter(item["difficulty"] for item in records).items())),
        "non_empty_input_count": sum(bool(item["input"].strip()) for item in records),
        "abstention_count": sum(item["rubric"]["should_abstain"] for item in records),
        "structured_output_count": sum(item["task_type"] == "structured_output" for item in records),
        "source_train_sha256": sha256_file(train_file),
        "test_sha256": sha256_file(source),
        "alpaca_view_sha256": sha256_file(output),
        "status": "draft_for_manual_review",
        "notes": (
            "V2 固定测试集仅供后续 Base/LoRA 同条件评测；当前尚未完成人工审核，"
            "不得用于训练、调参或生成最终效果结论。rubric 金标准以 engineering_test_v2.json 为准。"
        ),
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=Path("data/engineering_train.json"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--force", action="store_true", help="允许覆盖既有视图和 manifest")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest or args.source.with_name("engineering_test_v2_manifest.json")
    existing = [path for path in (args.output, manifest_path) if path.exists()]
    if existing and not args.force:
        names = ", ".join(str(path) for path in existing)
        print(f"拒绝覆盖既有文件：{names}；如确认覆盖请显式传入 --force。")
        return 1

    try:
        records = load_records(args.source)
        if not args.train_file.is_file():
            raise ValueError(f"训练集不存在：{args.train_file}")
        view = [
            {
                "id": item["id"],
                "instruction": item["instruction"],
                "input": item["input"],
                "output": item["reference_answer"],
            }
            for item in records
        ]
        write_json(args.output, view)
        manifest = build_manifest(records, args.source, args.output, args.train_file)
        write_json(manifest_path, manifest)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"生成失败：{exc}")
        return 1

    print(f"生成推理视图：{args.output} ({len(view)} 条)")
    print(f"生成 manifest：{manifest_path}")
    print(f"alpaca_view_sha256={manifest['alpaca_view_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
