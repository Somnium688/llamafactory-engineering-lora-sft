"""Leakage-safe prompt construction shared by Base and LoRA inference."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping


MODEL_SOURCE_FIELDS = ("instruction", "input")
FORBIDDEN_SOURCE_FIELDS = frozenset(
    {
        "reference_answer",
        "rubric",
        "required_concepts",
        "optional_concepts",
        "forbidden_claims",
        "scoring_notes",
        "leakage_review",
        "unique_scenario_note",
        "difficulty",
    }
)
MESSAGE_ROLES = ("user",)


def build_prompt_text(sample: Mapping[str, Any]) -> str:
    """Build prompt text exclusively from instruction and input."""
    instruction = sample.get("instruction")
    context = sample.get("input", "")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    if context is None:
        context = ""
    if not isinstance(context, str):
        raise ValueError("input must be a string")
    return instruction if not context else f"{instruction}\n\n上下文：\n{context}"


def build_messages(sample: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": build_prompt_text(sample)}]


def prompt_sha256(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def build_prompt(sample: Mapping[str, Any]) -> tuple[str, list[dict[str, str]], str]:
    text = build_prompt_text(sample)
    return text, [{"role": "user", "content": text}], prompt_sha256(text)

