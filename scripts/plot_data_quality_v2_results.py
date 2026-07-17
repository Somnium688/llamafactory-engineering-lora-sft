"""Generate the three frozen Data Quality V2 README figures.

The script reads existing manifests and evaluation results. It does not train,
run inference, modify datasets, or call an external judge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_MANIFEST = PROJECT_ROOT / "reports/data_quality_v2/data_v2_manifest.json"
BEHAVIOR_RESULTS = PROJECT_ROOT / "reports/data_quality_v2/holdout_v3_behavior_summary.json"
JUDGE_RESULTS = PROJECT_ROOT / "reports/data_quality_v2/holdout_v3_three_way_results.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "docs/images"

SYSTEM_ORDER = ("base", "baseline_adapter_v1", "data_quality_v2_adapter")
SYSTEM_LABELS = ("Base", "Old LoRA", "New LoRA")
SYSTEM_COLORS = ("#64748B", "#2563EB", "#F59E0B")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path.relative_to(PROJECT_ROOT).as_posix())


def plot_pipeline(manifest: dict[str, Any], output_path: Path) -> None:
    source_count = manifest["source"]["sample_count"]
    candidate_count = manifest["candidate"]["sample_count"]
    train_count = manifest["train"]["sample_count"]
    validation_count = manifest["validation"]["sample_count"]
    decisions = manifest["decision_counts"]

    if (source_count, candidate_count, train_count, validation_count) != (285, 277, 249, 28):
        raise ValueError("Frozen dataset counts no longer match the final README contract")

    stages = [
        ("V1 data", f"{source_count} samples", "#E2E8F0"),
        (
            "Quality audit",
            f"Rewrite {decisions['REWRITE']}  |  Drop {decisions['DROP']}\nAdd {decisions['new_blueprint']}",
            "#DBEAFE",
        ),
        ("V2 candidate", f"{candidate_count} samples", "#DBEAFE"),
        ("Family split", f"Train {train_count}\nValidation {validation_count}", "#DCFCE7"),
        ("SFT + LoRA", "2 epochs\nbest checkpoint-64", "#FEF3C7"),
        ("Holdout V3", "24 items\nBase / Old / New", "#F3E8FF"),
    ]

    fig, ax = plt.subplots(figsize=(14.5, 3.4))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    box_width = 1.9
    box_height = 1.35
    gap = 0.48
    start_x = 0.4
    y = 0.95

    for index, (title, detail, color) in enumerate(stages):
        x = start_x + index * (box_width + gap)
        box = FancyBboxPatch(
            (x, y),
            box_width,
            box_height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.1,
            edgecolor="#94A3B8",
            facecolor=color,
        )
        ax.add_patch(box)
        ax.text(x + box_width / 2, y + 0.88, title, ha="center", va="center", weight="bold", color="#0F172A")
        ax.text(x + box_width / 2, y + 0.42, detail, ha="center", va="center", fontsize=9, color="#334155")
        if index < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x + box_width + gap - 0.08, y + box_height / 2),
                xytext=(x + box_width + 0.08, y + box_height / 2),
                arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.5},
            )

    ax.text(0.4, 3.05, "Data Quality V2: from audit to frozen three-way evaluation", fontsize=15, weight="bold", color="#0F172A")
    ax.text(
        0.4,
        0.38,
        "Scenario-family overlap: 0  |  Holdout V3 high-similarity leakage: 0",
        fontsize=9.5,
        color="#475569",
    )
    save_figure(fig, output_path)


def plot_behavior(results: dict[str, Any], output_path: Path) -> None:
    roles = results["roles"]
    metrics = (
        ("generation_complete_count", "Generation complete"),
        ("severe_repetition_count", "Severe repetition"),
        ("reached_max_tokens_count", "Reached token limit"),
    )
    values = [[roles[role][metric] for metric, _ in metrics] for role in SYSTEM_ORDER]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = list(range(len(metrics)))
    width = 0.23
    for system_index, (label, color, row) in enumerate(zip(SYSTEM_LABELS, SYSTEM_COLORS, values)):
        offsets = [position + (system_index - 1) * width for position in x]
        bars = ax.bar(offsets, row, width=width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value}/24" for value in row], padding=3, fontsize=9)

    ax.set_title("Frozen Holdout V3: deterministic generation behavior", loc="left", pad=14, weight="bold")
    ax.text(0, 1.01, "Counts out of 24; higher completion is better, lower repetition/limit is better", transform=ax.transAxes, color="#475569", fontsize=9)
    ax.set_ylabel("Items (out of 24)")
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 26)
    ax.set_yticks(range(0, 25, 4))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    save_figure(fig, output_path)


def plot_judge(results: dict[str, Any], output_path: Path) -> None:
    dimensions = results["dimension_averages"]
    outcomes = results["outcome_metrics"]
    metrics = (
        ("technical_correctness", "Technical"),
        ("instruction_completion", "Instruction"),
        ("evidence_boundary", "Evidence"),
        ("clarity_and_actionability", "Clarity"),
    )

    fig, (ax, error_ax) = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw={"width_ratios": [3.2, 1.15]})
    x = list(range(len(metrics)))
    width = 0.23
    for system_index, (label, color, role) in enumerate(zip(SYSTEM_LABELS, SYSTEM_COLORS, SYSTEM_ORDER)):
        row = [dimensions[role][metric] for metric, _ in metrics]
        offsets = [position + (system_index - 1) * width for position in x]
        bars = ax.bar(offsets, row, width=width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in row], padding=3, fontsize=8, rotation=90)

    ax.set_title("Four judge dimensions", loc="left", pad=12, weight="bold")
    ax.set_ylabel("Mean binary score (0–1)")
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right")

    error_rates = [outcomes[role]["major_factual_error_rate"] * 100 for role in SYSTEM_ORDER]
    error_bars = error_ax.bar(SYSTEM_LABELS, error_rates, color=SYSTEM_COLORS, width=0.62)
    error_ax.bar_label(error_bars, labels=[f"{value:.1f}%" for value in error_rates], padding=3, fontsize=9)
    error_ax.set_title("Major factual error", loc="left", pad=12, weight="bold")
    error_ax.set_ylabel("Rate (%)")
    error_ax.set_ylim(0, 100)
    error_ax.set_yticks(range(0, 101, 20))
    error_ax.tick_params(axis="x", rotation=20)
    error_ax.grid(axis="y")
    error_ax.set_axisbelow(True)
    error_ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Frozen Holdout V3: fixed single-judge comparison", x=0.055, ha="left", fontsize=15, weight="bold", color="#0F172A")
    fig.text(0.055, 0.91, "Full zero-based axes; judge scores are not human ground truth", color="#475569", fontsize=9)
    fig.subplots_adjust(top=0.78, wspace=0.32)
    save_figure(fig, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_style()
    plot_pipeline(load_json(DATA_MANIFEST), output_dir / "data_quality_v2_pipeline.png")
    plot_behavior(load_json(BEHAVIOR_RESULTS), output_dir / "data_quality_v2_behavior_comparison.png")
    plot_judge(load_json(JUDGE_RESULTS), output_dir / "data_quality_v2_judge_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
