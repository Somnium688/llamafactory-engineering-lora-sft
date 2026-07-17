"""Pure text/token diagnostics for V2.0.3b-1; this module never runs a model."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Sequence


CHAT_SPECIAL_MARKERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|assistant|>",
    "<|user|>",
)


def ngram_repetition_ratio(token_ids: Sequence[int], n: int) -> float:
    """Return the fraction of n-gram occurrences beyond their first occurrence."""
    if n < 1:
        raise ValueError("n must be positive")
    total = len(token_ids) - n + 1
    if total <= 0:
        return 0.0
    grams = [tuple(token_ids[index : index + n]) for index in range(total)]
    return (len(grams) - len(set(grams))) / len(grams)


def longest_adjacent_repeat(token_ids: Sequence[int], minimum_block_tokens: int = 4) -> dict[str, int]:
    """Find the longest run made from an immediately repeated token block."""
    best = {"start": 0, "block_tokens": 0, "repeat_count": 0, "run_tokens": 0}
    length = len(token_ids)
    for block in range(minimum_block_tokens, length // 2 + 1):
        for start in range(0, length - 2 * block + 1):
            # Most candidate blocks differ at their boundary tokens.  Reject
            # those in O(1) before allocating and comparing two full slices;
            # this preserves the exact frozen decision while avoiding a large
            # analysis-only cost on 768-token generations.
            if (
                token_ids[start] != token_ids[start + block]
                or token_ids[start + block - 1] != token_ids[start + 2 * block - 1]
            ):
                continue
            block_value = token_ids[start : start + block]
            if block_value != token_ids[start + block : start + 2 * block]:
                continue
            count = 2
            while start + (count + 1) * block <= length:
                if token_ids[start + count * block : start + (count + 1) * block] != block_value:
                    break
                count += 1
            run = block * count
            if run > best["run_tokens"]:
                best = {
                    "start": start,
                    "block_tokens": block,
                    "repeat_count": count,
                    "run_tokens": run,
                }
    return best


def _normalize_segment(value: str) -> str:
    value = re.sub(r"^\s*(?:#{1,6}\s*|[-*+]\s+|\d+[.)、]\s*)", "", value)
    value = value.replace("**", "").replace("`", "")
    return re.sub(r"\s+", "", value).strip("：:。.!！?？；;")


def repeated_sentence_stats(text: str) -> dict[str, Any]:
    pieces = re.split(r"(?<=[。！？!?])|\n+", text)
    normalized = [_normalize_segment(piece) for piece in pieces]
    normalized = [piece for piece in normalized if len(piece) >= 8]
    counts = Counter(normalized)
    repeated = sorted(
        ({"sentence": sentence, "count": count} for sentence, count in counts.items() if count > 1),
        key=lambda item: (-item["count"], -len(item["sentence"]), item["sentence"]),
    )
    return {
        "maximum_identical_sentence_count": max(counts.values(), default=0),
        "repeated_sentences": repeated,
    }


def repeated_structure_stats(text: str) -> dict[str, Any]:
    paragraphs = [_normalize_segment(value) for value in re.split(r"\n\s*\n", text)]
    paragraphs = [value for value in paragraphs if len(value) >= 12]
    paragraph_counts = Counter(paragraphs)
    headings = []
    for line in text.splitlines():
        match = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line)
        if not match:
            match = re.match(r"^\s*(?:[-*+]\s+|\d+[.)、]\s*)?\*\*(.+?)\*\*\s*$", line)
        if match:
            headings.append(_normalize_segment(match.group(1)))
    heading_counts = Counter(headings)
    return {
        "repeated_paragraph": any(count > 1 for count in paragraph_counts.values()),
        "repeated_title": any(count > 1 for count in heading_counts.values()),
        "repeated_paragraph_count": sum(count - 1 for count in paragraph_counts.values() if count > 1),
        "repeated_title_count": sum(count - 1 for count in heading_counts.values() if count > 1),
    }


def json_is_closed(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{" or stripped[-1] not in "]}":
        return False
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def ending_analysis(text: str) -> dict[str, Any]:
    stripped = text.rstrip()
    if not stripped:
        return {"complete": False, "ending_type": "empty", "half_sentence": True, "evidence": "empty"}
    if json_is_closed(stripped):
        return {"complete": True, "ending_type": "json_closed", "half_sentence": False, "evidence": stripped[-1]}
    last_line = stripped.splitlines()[-1].strip()
    complete_punctuation = stripped[-1] in "。！？!?"
    list_line = bool(re.match(r"^(?:[-*+]\s+|\d+[.)、]\s*)", last_line))
    list_complete = list_line and stripped[-1] in "。！？!?；;]}`"
    unclosed_code_fence = stripped.count("```") % 2 == 1
    bracket_pairs = (("(", ")"), ("（", "）"), ("[", "]"), ("{", "}"))
    unclosed_bracket = any(stripped.count(left) > stripped.count(right) for left, right in bracket_pairs)
    incomplete_suffix = bool(
        re.search(r"(?:，|、|：|:|；|;|并|以及|例如|包括|确保|通过|从而|需要|可以|如果|则|和|或|为|是|只是)\s*$", stripped)
    )
    complete = complete_punctuation or list_complete
    half_sentence = unclosed_code_fence or unclosed_bracket or incomplete_suffix or not complete
    if unclosed_code_fence:
        evidence = "unclosed_code_fence"
    elif unclosed_bracket:
        evidence = "unclosed_bracket"
    elif incomplete_suffix:
        evidence = f"incomplete_suffix:{stripped[-12:]}"
    elif complete:
        evidence = f"complete_marker:{stripped[-1]}"
    else:
        evidence = f"no_complete_marker:{stripped[-12:]}"
    ending_type = "sentence_punctuation" if complete_punctuation else "list_complete" if list_complete else "incomplete"
    return {"complete": complete, "ending_type": ending_type, "half_sentence": half_sentence, "evidence": evidence}


def tail_new_information_ratio(token_ids: Sequence[int], tail_size: int = 128, n: int = 4) -> float:
    """Measure tail n-gram novelty against all n-grams before the tail."""
    if len(token_ids) < n:
        return 1.0 if token_ids else 0.0
    split = max(0, len(token_ids) - tail_size)
    prior = {
        tuple(token_ids[index : index + n])
        for index in range(max(0, split - n + 1))
    }
    tail_start = max(0, split - n + 1)
    tail_grams = [
        tuple(token_ids[index : index + n])
        for index in range(tail_start, len(token_ids) - n + 1)
        if index >= split
    ]
    if not tail_grams:
        return 1.0
    return sum(gram not in prior for gram in tail_grams) / len(tail_grams)


def contains_self_qa(text: str) -> bool:
    patterns = (
        r"(?:^|\n)\s*(?:用户|User)\s*[:：]",
        r"(?:^|\n)\s*(?:助手|Assistant)\s*[:：]",
        r"(?:^|\n)\s*(?:问题|Question)\s*[:：].*(?:\n|.)*(?:回答|Answer)\s*[:：]",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) for pattern in patterns)


def leaked_special_markers(text: str) -> list[str]:
    return [marker for marker in CHAT_SPECIAL_MARKERS if marker in text]


def eos_configuration_matches(
    eos_token: str | None,
    eos_token_id: int | None,
    im_end_token_id: int,
    generate_eos_token_id: int,
    chat_template: str,
) -> bool:
    return (
        eos_token == "<|im_end|>"
        and eos_token_id is not None
        and int(eos_token_id) == int(im_end_token_id) == int(generate_eos_token_id)
        and "<|im_end|>" in chat_template
    )


def repetition_is_obvious(metrics: dict[str, Any]) -> bool:
    """Conservative rule: length alone never triggers this decision."""
    return any(
        (
            metrics["repeat_4gram_ratio"] >= 0.50,
            metrics["repeat_4gram_ratio"] >= 0.35
            and metrics["last_128_tokens_new_information_ratio"] <= 0.25,
            metrics["same_sentence_max_repetitions"] >= 3,
            metrics["longest_continuous_repeat_tokens"] >= 24,
            metrics["repeated_paragraph"],
            metrics["repeated_title"],
        )
    )


def classify_capped_output(metrics: dict[str, Any], eos_configuration_correct: bool) -> str:
    if not eos_configuration_correct:
        return "eos_configuration_suspected"
    if repetition_is_obvious(metrics):
        return "repetitive_generation"
    if metrics["ending"]["half_sentence"]:
        return "coherent_but_truncated"
    if metrics["ending"]["complete"]:
        return "completed_but_continued"
    return "uncertain"
