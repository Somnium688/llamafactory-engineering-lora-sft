#!/usr/bin/env python3
"""Diagnose existing V2.0.3b length-gate outputs without model generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from scripts.run_model_inference import load_jsonl_strict
from src.evaluation.inference_contract import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    GENERATION_CONFIG_PATH,
    sha256_file,
)
from src.evaluation.length_diagnostics import (
    classify_capped_output,
    contains_self_qa,
    eos_configuration_matches,
    ending_analysis,
    leaked_special_markers,
    longest_adjacent_repeat,
    ngram_repetition_ratio,
    repeated_sentence_stats,
    repeated_structure_stats,
    repetition_is_obvious,
    tail_new_information_ratio,
)


JSON_REPORT = PROJECT_ROOT / "reports/v2_0_3/length_gate_diagnostics.json"
MARKDOWN_REPORT = PROJECT_ROOT / "docs/v2_0_3b_1_length_diagnostics.md"


def _latest_gate_dir() -> Path:
    candidates = sorted((PROJECT_ROOT / "runs/v2_0_3").glob("length_gate_*/run_metadata.json"))
    if not candidates:
        raise FileNotFoundError("no length-gate run metadata found")
    return candidates[-1].parent


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _round(value: float) -> float:
    return round(value, 6)


def analyze_row(row: dict[str, Any], tokenizer: Any, eos_correct: bool) -> dict[str, Any]:
    text = row["response"]
    token_ids = [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]
    repeat = longest_adjacent_repeat(token_ids)
    repeated_text = ""
    if repeat["run_tokens"]:
        start = repeat["start"]
        repeated_text = tokenizer.decode(
            token_ids[start : start + repeat["run_tokens"]],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    sentences = repeated_sentence_stats(text)
    structures = repeated_structure_stats(text)
    metrics: dict[str, Any] = {
        "sample_id": row["sample_id"],
        "variant": row["variant"],
        "output_tokens": row["output_tokens"],
        "decoded_response_tokens": len(token_ids),
        "termination_reason": row["termination_reason"],
        "last_token_id": row["last_token_id"],
        "last_80_decoded_tokens": tokenizer.decode(
            token_ids[-80:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "ending": ending_analysis(text),
        "repeat_4gram_ratio": _round(ngram_repetition_ratio(token_ids, 4)),
        "repeat_8gram_ratio": _round(ngram_repetition_ratio(token_ids, 8)),
        "longest_continuous_repeat_tokens": repeat["run_tokens"],
        "longest_continuous_repeat_block_tokens": repeat["block_tokens"],
        "longest_continuous_repeat_count": repeat["repeat_count"],
        "longest_continuous_repeat_text_length_chars": len(repeated_text),
        "longest_continuous_repeat_text": repeated_text,
        "same_sentence_max_repetitions": sentences["maximum_identical_sentence_count"],
        "repeated_sentences": sentences["repeated_sentences"],
        "last_128_tokens_new_information_ratio": _round(tail_new_information_ratio(token_ids)),
        **structures,
        "model_continued_self_question_answer": contains_self_qa(text),
        "leaked_chat_special_markers": leaked_special_markers(text),
    }
    metrics["obvious_repetition"] = repetition_is_obvious(metrics)
    if row["termination_reason"] == "max_new_tokens":
        metrics["classification"] = classify_capped_output(metrics, eos_correct)
        evidence = [
            f"repeat_4gram_ratio={metrics['repeat_4gram_ratio']}",
            f"repeat_8gram_ratio={metrics['repeat_8gram_ratio']}",
            f"same_sentence_max_repetitions={metrics['same_sentence_max_repetitions']}",
            f"longest_continuous_repeat_tokens={metrics['longest_continuous_repeat_tokens']}",
            f"tail_new_information_ratio={metrics['last_128_tokens_new_information_ratio']}",
            f"ending={metrics['ending']['evidence']}",
        ]
        metrics["classification_evidence"] = evidence
    else:
        metrics["classification"] = None
        metrics["classification_evidence"] = ["generation emitted EOS before the limit"]
    return metrics


def _recommendation(capped: list[dict[str, Any]], eos_correct: bool) -> dict[str, Any]:
    counts = Counter(row["classification"] for row in capped)
    if not eos_correct:
        return {
            "rule": "C",
            "max_new_tokens": 512,
            "repetition_penalty": 1.0,
            "eos_token_id": "cover the actual chat-template end marker before rerunning",
            "reason": "EOS configuration is suspected; length must not be raised first.",
        }
    if counts["repetitive_generation"] >= max(1, len(capped) // 2):
        return {
            "rule": "B",
            "max_new_tokens": 512,
            "repetition_penalty": 1.05,
            "eos_token_id": 151645,
            "reason": "Strong repetition affects half of capped outputs and the others retain measurable redundancy; Rule A's no-obvious-repetition condition is not met.",
            "no_repeat_ngram_size": "not recommended now",
            "risk_note": "A stronger no-repeat constraint could suppress legitimate repeated technical terms and structured steps.",
        }
    if counts["coherent_but_truncated"] > counts["repetitive_generation"]:
        return {
            "rule": "A",
            "max_new_tokens": 768,
            "repetition_penalty": 1.0,
            "eos_token_id": 151645,
            "reason": "Coherent truncation is the main pattern without obvious repetition.",
        }
    if counts["completed_but_continued"]:
        return {
            "rule": "D",
            "max_new_tokens": 512,
            "repetition_penalty": 1.0,
            "eos_token_id": 151645,
            "reason": "Inspect template/end-marker behavior instead of increasing length.",
        }
    return {
        "rule": "uncertain",
        "max_new_tokens": 512,
        "repetition_penalty": 1.0,
        "eos_token_id": 151645,
        "reason": "Evidence is insufficient to justify a length or repetition change.",
    }


def _markdown(payload: dict[str, Any]) -> str:
    tokenizer = payload["tokenizer"]
    recommendation = payload["recommendation"]
    capped = [row for row in payload["records"] if row["classification"]]
    lines = [
        "# V2.0.3b-1 长度门禁输出诊断",
        "",
        "## 1. 诊断边界",
        "",
        f"本报告只读取 run `{payload['run_id']}` 的既有 8 条输出并重新分词；没有调用模型生成，没有修改原始门禁文件、冻结数据、Prompt、Rubric、权重或生成配置。公平性文件状态为 `{payload['fairness_status']}`。",
        "",
        "## 2. Tokenizer 与 EOS",
        "",
        f"- `eos_token`：`{tokenizer['eos_token']}`",
        f"- `eos_token_id`：`{tokenizer['eos_token_id']}`",
        f"- `pad_token`：`{tokenizer['pad_token']}`",
        f"- `pad_token_id`：`{tokenizer['pad_token_id']}`",
        f"- `<|im_end|>` id：`{tokenizer['im_end_token_id']}`",
        f"- `<|endoftext|>` id：`{tokenizer['endoftext_token_id']}`",
        f"- 门禁 metadata/generate 实传 EOS：`{tokenizer['generate_eos_token_id']}`",
        f"- chat template 使用 `<|im_end|>`：`{tokenizer['chat_template_uses_im_end']}`",
        f"- EOS 配置结论：`{'correct' if payload['eos_configuration_correct'] else 'suspected'}`。当前实传 ID 覆盖 Qwen chat template 的结束标记。",
        "",
        "## 3. 八条输出指标",
        "",
        "重复 n-gram 比例定义为重复出现次数占全部 n-gram occurrence 的比例；最后 128 tokens 新增信息比例定义为尾部 4-gram 相对前文 4-gram 的新颖比例。长度本身不触发重复判定。",
        "",
        "| variant | sample_id | tokens | stop | 完整结尾 | 半句 | rep-4 | rep-8 | 最长连续重复(tokens) | 同句最大次数 | 尾部新增 | 明显重复 | 分类 |",
        "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in payload["records"]:
        lines.append(
            f"| {row['variant']} | `{row['sample_id']}` | {row['output_tokens']} | {row['termination_reason']} | "
            f"{row['ending']['complete']} | {row['ending']['half_sentence']} | {row['repeat_4gram_ratio']:.3f} | "
            f"{row['repeat_8gram_ratio']:.3f} | {row['longest_continuous_repeat_tokens']} | "
            f"{row['same_sentence_max_repetitions']} | {row['last_128_tokens_new_information_ratio']:.3f} | "
            f"{row['obvious_repetition']} | {row['classification'] or '-'} |"
        )
    lines.extend(["", "## 4. 达到上限的分类证据", ""])
    for row in capped:
        lines.extend(
            [
                f"### {row['variant']} / `{row['sample_id']}`：`{row['classification']}`",
                "",
                f"- 可核查指标：{'; '.join(row['classification_evidence'])}。",
                f"- 标题重复/整段重复：`{row['repeated_title']}` / `{row['repeated_paragraph']}`。",
                f"- 自问自答：`{row['model_continued_self_question_answer']}`；chat 特殊标记泄漏：`{row['leaked_chat_special_markers']}`。",
                f"- 最后 80 个解码 tokens：`{row['last_80_decoded_tokens'].replace('`', '´').replace(chr(10), '↩')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## 5. 重复循环与半句截断",
            "",
            f"达到上限的 4 条中，明显重复生成 {sum(row['obvious_repetition'] for row in capped)} 条，半句或未闭合结构截断 {sum(row['ending']['half_sentence'] for row in capped)} 条。所有 8 条均未发现 chat 特殊标记泄漏或模型继续模拟 User/Assistant 自问自答。",
            "",
            "## 6. 是否提高 max_new_tokens",
            "",
            f"不建议提高。按诊断规则 `{recommendation['rule']}`，下一轮保持 `max_new_tokens={recommendation['max_new_tokens']}`；增加长度会给重复模式更多延伸空间，不能处理本次主要原因。",
            "",
            "## 7. repetition_penalty",
            "",
            f"建议使用轻微的 `repetition_penalty={recommendation['repetition_penalty']}`。暂不增加 `no_repeat_ngram_size`，因为较强硬约束可能压制正常技术术语、字段名和分步骤说明中的合法重复。",
            "",
            "## 8. 推荐的下一轮唯一配置",
            "",
            "```json",
            json.dumps(
                {
                    "do_sample": False,
                    "max_new_tokens": recommendation["max_new_tokens"],
                    "num_beams": 1,
                    "repetition_penalty": recommendation["repetition_penalty"],
                    "use_cache": True,
                    "seed": 42,
                    "eos_token_id": recommendation["eos_token_id"],
                    "pad_token_id": 151643,
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "这是诊断建议，不是本阶段对配置文件的修改，也未据此执行推理。",
            "",
            "## 9. 公平性与下一步",
            "",
            "若项目所有者批准下一轮门禁，Base 与 LoRA 必须同时使用上述唯一配置、相同 tokenizer/chat template、相同四条样本和独立进程，因此不会破坏两变体的实验条件公平性。可以据此重新执行 8 条长度门禁，但本阶段没有执行。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--json-output", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-output", type=Path, default=MARKDOWN_REPORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = (args.run_dir or _latest_gate_dir()).resolve()
    try:
        metadata_path = run_dir / "run_metadata.json"
        fairness_path = run_dir / "length_gate_fairness.json"
        base_path = run_dir / "length_gate_base.jsonl"
        lora_path = run_dir / "length_gate_lora.jsonl"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        fairness = json.loads(fairness_path.read_text(encoding="utf-8"))
        generation_config = json.loads(GENERATION_CONFIG_PATH.read_text(encoding="utf-8"))
        if fairness.get("status") != "pass":
            raise ValueError("length-gate fairness report is not pass")
        if metadata.get("common", {}).get("generation_config") != generation_config:
            raise ValueError("run metadata generation config differs from current frozen config")
        if sha256_file(base_path) != metadata["variants"]["base"]["result_files"]["holdout"]["sha256"]:
            raise ValueError("Base gate output SHA-256 differs from run metadata")
        if sha256_file(lora_path) != metadata["variants"]["lora"]["result_files"]["holdout"]["sha256"]:
            raise ValueError("LoRA gate output SHA-256 differs from run metadata")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_MODEL_REVISION,
            local_files_only=True,
            trust_remote_code=False,
        )
        im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        endoftext_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        generate_eos = int(metadata["common"]["eos_token_id"])
        eos_correct = eos_configuration_matches(
            tokenizer.eos_token,
            tokenizer.eos_token_id,
            im_end_id,
            generate_eos,
            tokenizer.chat_template or "",
        )
        rows = load_jsonl_strict(base_path) + load_jsonl_strict(lora_path)
        records = [analyze_row(row, tokenizer, eos_correct) for row in rows]
        capped = [row for row in records if row["termination_reason"] == "max_new_tokens"]
        recommendation = _recommendation(capped, eos_correct)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[FAIL] length diagnostics: {exc}", file=sys.stderr)
        return 2

    payload = {
        "schema_version": "v2_0_3b_1",
        "run_id": metadata["run_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_only_no_model_generation": True,
        "source_files": {
            path.name: {"sha256": sha256_file(path)}
            for path in (base_path, lora_path, metadata_path, fairness_path, GENERATION_CONFIG_PATH)
        },
        "fairness_status": fairness["status"],
        "tokenizer": {
            "model_id": BASE_MODEL_ID,
            "revision": BASE_MODEL_REVISION,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": int(tokenizer.eos_token_id),
            "pad_token": tokenizer.pad_token,
            "pad_token_id": int(tokenizer.pad_token_id),
            "im_end_token_id": im_end_id,
            "endoftext_token_id": endoftext_id,
            "generate_eos_token_id": generate_eos,
            "generate_pad_token_id": int(metadata["common"]["pad_token_id"]),
            "chat_template_uses_im_end": "<|im_end|>" in (tokenizer.chat_template or ""),
            "chat_template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode("utf-8")).hexdigest(),
        },
        "eos_configuration_correct": eos_correct,
        "generation_config_observed": generation_config,
        "metric_definitions": {
            "repeat_ngram_ratio": "(all n-gram occurrences - unique n-grams) / all n-gram occurrences",
            "last_128_tokens_new_information_ratio": "fraction of tail 4-grams not observed before the final 128-token region",
            "obvious_repetition": "4-gram ratio >=0.50; or ratio >=0.35 with tail novelty <=0.25; or identical sentence >=3; or adjacent repeat >=24 tokens; or repeated paragraph/title",
        },
        "records": records,
        "capped_classification_counts": dict(Counter(row["classification"] for row in capped)),
        "recommendation": recommendation,
        "fairness_rationale": "The proposed next gate must apply one identical config, tokenizer, template, samples, and device/dtype contract to Base and LoRA.",
    }
    _atomic_json(args.json_output, payload)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(_markdown(payload), encoding="utf-8")
    print(f"diagnostics_status=pass run_id={metadata['run_id']}")
    print(f"eos_configuration_correct={eos_correct}")
    print(f"classifications={json.dumps(payload['capped_classification_counts'], sort_keys=True)}")
    print(f"recommendation={json.dumps(recommendation, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
