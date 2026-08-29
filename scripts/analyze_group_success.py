#!/usr/bin/env python3
"""Recover and plot discrete per-prompt group-success distributions.

For these runs, W&B keeps one row per unique prompt but retains that response's
binary reward and group-normalized advantage. Since the success count is one
of 0,...,G, reward plus advantage can be inverted exactly. The script also
reads evaluation parquet files containing pass_rate_rewards vectors.

Example:
  python scripts/analyze_group_success.py \
    --wandb-run Qwen-3B=wandb/run-20260616_203016-890r5x39 \
    --wandb-run Qwen-Math-1.5B=wandb/run-20260819_102712-q7jx6w9w \
    --output-prefix analysis/group_success/model_init \
    --stacked-step-plot analysis/group_success/model_init_stacked.png
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Group:
    label: str
    source: str
    step: int
    prompt_sha1: str
    successes: int
    group_size: int
    reward: float | None = None
    advantage: float | None = None
    error: float | None = None
    source_file: str = ""

    @property
    def rho(self) -> float:
        return self.successes / self.group_size


def labeled_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("expected non-empty LABEL=PATH")
    return label, Path(path).expanduser()


def wandb_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text()) or {}
    return {
        key: value.get("value") if isinstance(value, dict) and "value" in value else value
        for key, value in raw.items()
    }


def sha1(value: Any) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(value.encode()).hexdigest()


def alpha_at(config: dict[str, Any], step: int) -> float:
    if not config.get("scale_rewards", True):
        return 1.0
    start = config.get("reward_scale_alpha_start")
    if start is None:
        return float(config.get("reward_scale_alpha", 0.5))
    end = float(config.get("reward_scale_alpha_end", 1.0))
    max_steps = int(config.get("max_steps") or 0)
    progress = 0.0 if max_steps <= 0 else min(max(step, 0) / max_steps, 1.0)
    schedule = config.get("reward_scale_alpha_schedule", "linear")
    if schedule == "cosine":
        progress = 0.5 * (1 - math.cos(math.pi * progress))
    elif schedule != "linear":
        raise ValueError(f"unsupported alpha schedule: {schedule}")
    return float(start) + (end - float(start)) * progress


def expected_advantage(
    reward: float, successes: int, group_size: int, alpha: float, config: dict[str, Any]
) -> float:
    rho = successes / group_size
    value = 0.0 if successes in (0, group_size) else reward - rho
    if successes not in (0, group_size) and config.get("scale_rewards", True):
        # The trainer calls torch.std with its default Bessel correction.
        std = math.sqrt(group_size / (group_size - 1) * rho * (1 - rho))
        value /= (std + 1e-4) ** (2 - 2 * alpha)
    if config.get("scale_advantage_by_group_mean_exp", False):
        value *= math.exp(-rho / float(config.get("exp_temperature", 1.0)))
    return value


def invert(
    reward: float, advantage: float, group_size: int, alpha: float, config: dict[str, Any]
) -> tuple[int, float, float]:
    if not (math.isclose(reward, 0, abs_tol=1e-6) or math.isclose(reward, 1, abs_tol=1e-6)):
        raise ValueError(f"non-binary reward: {reward}")
    reward = float(reward >= 0.5)
    candidates = range(1, group_size + 1) if reward else range(group_size)
    scored = sorted(
        (abs(advantage - expected_advantage(reward, k, group_size, alpha, config)), k)
        for k in candidates
    )
    return scored[0][1], scored[0][0], scored[1][0] - scored[0][0]


def table_index(path: Path) -> int:
    match = re.search(r"completions_(\d+)_", path.name)
    return int(match.group(1)) if match else 0


def read_wandb(
    label: str, run: Path, group_size: int, reward_column: str, max_error: float
) -> list[Group]:
    config = wandb_config(run / "files/config.yaml")
    table_dir = run / "files/media/table"
    if not table_dir.is_dir():
        raise ValueError(f"{run} has no local W&B completion tables")
    if int(config.get("num_generations") or 0) != group_size:
        raise ValueError(f"{label}: num_generations does not equal {group_size}")
    if not config.get("wandb_log_unique_prompts", False):
        raise ValueError(f"{label}: this reader expects one-row-per-prompt W&B tables")
    if config.get("scale_advantage_by_group_mean_exp", False) and config.get(
        "softmax_normalisation", False
    ):
        raise ValueError(
            f"{label}: batch-softmax advantage inversion is unsupported; use checkpoint resampling"
        )
    generation_batch = int(config.get("generation_batch_size") or 0)
    expected_rows = generation_batch // group_size
    if expected_rows <= 0:
        raise ValueError(f"{label}: missing generation_batch_size")

    groups: list[Group] = []
    tables = 0
    min_margin = math.inf
    for path in sorted(table_dir.glob("*.table.json"), key=table_index):
        table = json.loads(path.read_text())
        columns, rows = table.get("columns", []), table.get("data", [])
        idx = {column: i for i, column in enumerate(columns)}
        if len(rows) != expected_rows or not {
            "step",
            "prompt",
            reward_column,
            "advantage",
        }.issubset(idx):
            continue  # Evaluation tables have a different G and row count.
        reward_columns = [column for column in columns if column.endswith("_reward")]
        if reward_columns != [reward_column]:
            raise ValueError(f"{label}: expected one reward column, found {reward_columns}")
        tables += 1
        step = int(float(rows[0][idx["step"]]))
        # Generation occurs immediately before the displayed optimization/log step.
        alpha = alpha_at(config, max(step - 1, 0))
        for row in rows:
            reward, advantage = float(row[idx[reward_column]]), float(row[idx["advantage"]])
            successes, error, margin = invert(reward, advantage, group_size, alpha, config)
            if error > max_error:
                raise ValueError(
                    f"{label}: inversion error {error:.3g} at step {step} exceeds {max_error:g}"
                )
            min_margin = min(min_margin, margin)
            groups.append(
                Group(
                    label,
                    "wandb_advantage_inversion",
                    step,
                    sha1(row[idx["prompt"]]),
                    successes,
                    group_size,
                    reward,
                    advantage,
                    error,
                    str(path),
                )
            )
    if not groups:
        raise ValueError(f"{label}: no training completion tables matched")
    print(
        f"{label}: {len(groups)} groups from {tables} stages; "
        f"max error={max(group.error or 0 for group in groups):.3g}, "
        f"minimum candidate margin={min_margin:.3g}"
    )
    return groups


def checkpoint_step(path: Path) -> int:
    matches = re.findall(r"checkpoint-(\d+)", str(path))
    return int(matches[-1]) if matches else 0


def read_parquet(label: str, path: Path, group_size: int, reward_column: str) -> list[Group]:
    import pyarrow.parquet as pq

    schema = pq.ParquetFile(path).schema_arrow.names
    if reward_column not in schema:
        raise ValueError(f"{path} has no {reward_column}")
    columns = [reward_column] + (["prompt"] if "prompt" in schema else [])
    table = pq.read_table(path, columns=columns)
    vectors = table[reward_column].to_pylist()
    prompts = table["prompt"].to_pylist() if "prompt" in columns else range(len(vectors))
    groups = []
    for row_number, (vector, prompt) in enumerate(zip(vectors, prompts)):
        if vector is None or len(vector) < group_size:
            raise ValueError(f"{path}: row {row_number} has fewer than G rewards")
        values = vector[:group_size]  # One G-sample per prompt if G_eval > G.
        if any(value is None or float(value) not in (0.0, 1.0) for value in values):
            raise ValueError(f"{path}: row {row_number} has missing/non-binary rewards")
        groups.append(
            Group(
                label,
                "parquet_reward_vector",
                checkpoint_step(path),
                sha1(prompt),
                sum(float(value) == 1 for value in values),
                group_size,
                source_file=str(path),
            )
        )
    print(f"{label}: {len(groups)} groups from {path} (first G rewards per prompt)")
    return groups


def counts(groups: list[Group], group_size: int) -> dict[tuple[str, int | str], Counter[int]]:
    result: dict[tuple[str, int | str], Counter[int]] = {}
    for group in groups:
        result.setdefault((group.label, group.step), Counter())[group.successes] += 1
        result.setdefault((group.label, "pooled"), Counter())[group.successes] += 1
    for counter in result.values():
        for k in range(group_size + 1):
            counter[k] += 0
    return result


def stage_key(item: tuple[str, int | str]) -> tuple[str, float]:
    return item[0], math.inf if item[1] == "pooled" else int(item[1])


def write_csvs(
    groups: list[Group], prefix: Path, group_size: int
) -> tuple[Path, Path, Path, Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    group_path = prefix.with_name(prefix.name + "_groups.csv")
    dist_path = prefix.with_name(prefix.name + "_distribution.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    diagnostics_path = prefix.with_name(prefix.name + "_training_diagnostics.csv")
    with group_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "label",
                "source",
                "step",
                "prompt_sha1",
                "successes",
                "group_size",
                "rho",
                "retained_reward",
                "retained_advantage",
                "inversion_error",
                "source_file",
            ]
        )
        for group in sorted(groups, key=lambda row: (row.label, row.step, row.prompt_sha1)):
            writer.writerow(
                [
                    group.label,
                    group.source,
                    group.step,
                    group.prompt_sha1,
                    group.successes,
                    group.group_size,
                    group.rho,
                    group.reward,
                    group.advantage,
                    group.error,
                    group.source_file,
                ]
            )

    by_stage = counts(groups, group_size)
    with dist_path.open("w", newline="") as dist_file, summary_path.open(
        "w", newline=""
    ) as summary_file:
        dist, summary = csv.writer(dist_file), csv.writer(summary_file)
        dist.writerow(["label", "stage", "successes", "G", "rho", "count", "fraction", "n"])
        summary.writerow(
            ["label", "stage", "n", "mean_rho", "p_all_wrong", "p_mixed", "p_all_correct"]
        )
        for (label, stage), counter in sorted(
            by_stage.items(), key=lambda item: stage_key(item[0])
        ):
            total = sum(counter.values())
            for k in range(group_size + 1):
                dist.writerow(
                    [label, stage, k, group_size, k / group_size, counter[k], counter[k] / total, total]
                )
            summary.writerow(
                [
                    label,
                    stage,
                    total,
                    sum(k * n for k, n in counter.items()) / (group_size * total),
                    counter[0] / total,
                    sum(counter[k] for k in range(1, group_size)) / total,
                    counter[group_size] / total,
                ]
            )
    # A plot-ready table containing exactly the three stacked categories.
    with diagnostics_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "label",
                "step",
                "n",
                "mean_rho",
                "all_wrong_count",
                "all_wrong_fraction",
                "mixed_count",
                "mixed_fraction",
                "all_correct_count",
                "all_correct_fraction",
            ]
        )
        for (label, stage), counter in sorted(
            by_stage.items(), key=lambda item: stage_key(item[0])
        ):
            if stage == "pooled":
                continue
            total = sum(counter.values())
            mixed = sum(counter[k] for k in range(1, group_size))
            writer.writerow(
                [
                    label,
                    stage,
                    total,
                    sum(k * n for k, n in counter.items()) / (group_size * total),
                    counter[0],
                    counter[0] / total,
                    mixed,
                    mixed / total,
                    counter[group_size],
                    counter[group_size] / total,
                ]
            )
    return group_path, dist_path, summary_path, diagnostics_path


def make_plot(groups: list[Group], group_size: int, path: Path, stages: list[int | str]) -> None:
    """Draw a dependency-light PNG/JPEG figure with Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    by_stage = counts(groups, group_size)
    labels = sorted({group.label for group in groups})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    ncols = min(3, len(stages))
    nrows = math.ceil(len(stages) / ncols)
    panel_width, panel_height = 580, 430
    image = Image.new("RGB", (panel_width * ncols, panel_height * nrows), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        small = ImageFont.truetype("DejaVuSans.ttf", 12)
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = small = title_font = ImageFont.load_default()

    for panel, stage in enumerate(stages):
        col, row = panel % ncols, panel // ncols
        ox, oy = col * panel_width, row * panel_height
        left, right = ox + 72, ox + panel_width - 24
        top, bottom = oy + 70, oy + panel_height - 72
        fractions: dict[str, list[float]] = {}
        for label in labels:
            counter = by_stage.get((label, stage))
            if counter:
                total = sum(counter.values())
                fractions[label] = [counter[k] / total for k in range(group_size + 1)]
        ymax = max((value for values in fractions.values() for value in values), default=0.1)
        ymax = max(0.1, math.ceil(ymax * 10) / 10)
        title = "pooled selected stages" if stage == "pooled" else f"training step {stage}"
        title_width = draw.textbbox((0, 0), title, font=title_font)[2]
        draw.text(((left + right - title_width) / 2, oy + 16), title, fill="black", font=title_font)

        for tick in range(6):
            value = ymax * tick / 5
            y = bottom - (bottom - top) * tick / 5
            draw.line((left, y, right, y), fill="#dddddd", width=1)
            tick_text = f"{value:.2f}"
            width = draw.textbbox((0, 0), tick_text, font=small)[2]
            draw.text((left - width - 8, y - 7), tick_text, fill="#444444", font=small)
        draw.line((left, top, left, bottom), fill="black", width=2)
        draw.line((left, bottom, right, bottom), fill="black", width=2)

        coordinates: dict[int, float] = {}
        for k in range(group_size + 1):
            x = left + (right - left) * k / group_size
            coordinates[k] = x
            draw.line((x, bottom, x, bottom + 5), fill="black", width=1)
            label = f"{k}/{group_size}"
            width = draw.textbbox((0, 0), label, font=small)[2]
            draw.text((x - width / 2, bottom + 9), label, fill="#333333", font=small)
        for series, (label, values) in enumerate(fractions.items()):
            color = colors[series % len(colors)]
            points = [
                (coordinates[k], bottom - (bottom - top) * value / ymax)
                for k, value in enumerate(values)
            ]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            for x, y in points:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline="white")
            legend_x = left + series * (right - left) / max(len(fractions), 1)
            draw.line((legend_x, oy + 51, legend_x + 18, oy + 51), fill=color, width=3)
            draw.text((legend_x + 23, oy + 43), label, fill="#222222", font=small)

        x_title = "group success rate rho_hat"
        width = draw.textbbox((0, 0), x_title, font=font)[2]
        draw.text(((left + right - width) / 2, bottom + 39), x_title, fill="black", font=font)
        draw.text((ox + 7, top - 26), "fraction of groups", fill="black", font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def make_stacked_step_plot(groups: list[Group], group_size: int, path: Path) -> None:
    """Plot all-wrong, mixed, and all-correct fractions over training steps."""
    from PIL import Image, ImageDraw, ImageFont

    by_stage = counts(groups, group_size)
    labels = sorted({group.label for group in groups})
    steps = sorted({group.step for group in groups})
    panel_width, panel_height = 1280, 420
    image = Image.new("RGB", (panel_width, panel_height * len(labels)), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        small = ImageFont.truetype("DejaVuSans.ttf", 12)
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    except OSError:
        font = small = title_font = ImageFont.load_default()

    categories = [
        ("all-wrong", "#D55E00"),
        ("mixed", "#56B4E9"),
        ("all-correct", "#009E73"),
    ]
    for panel, label in enumerate(labels):
        oy = panel * panel_height
        left, right = 82, panel_width - 28
        top, bottom = oy + 76, oy + panel_height - 72
        title_width = draw.textbbox((0, 0), label, font=title_font)[2]
        draw.text(
            ((left + right - title_width) / 2, oy + 15),
            label,
            fill="black",
            font=title_font,
        )

        legend_width = sum(
            24 + draw.textbbox((0, 0), name, font=small)[2] + 22
            for name, _ in categories
        )
        legend_x = (left + right - legend_width) / 2
        for name, color in categories:
            draw.rectangle((legend_x, oy + 48, legend_x + 16, oy + 60), fill=color)
            draw.text((legend_x + 22, oy + 45), name, fill="#222222", font=small)
            legend_x += 24 + draw.textbbox((0, 0), name, font=small)[2] + 22

        for tick in range(5):
            value = tick / 4
            y = bottom - (bottom - top) * value
            draw.line((left, y, right, y), fill="#dddddd", width=1)
            tick_text = f"{value:.2f}"
            width = draw.textbbox((0, 0), tick_text, font=small)[2]
            draw.text((left - width - 8, y - 7), tick_text, fill="#444444", font=small)
        draw.line((left, top, left, bottom), fill="black", width=2)
        draw.line((left, bottom, right, bottom), fill="black", width=2)

        if len(steps) == 1:
            x_positions = {steps[0]: (left + right) / 2}
            bar_width = 36
        else:
            slot = (right - left) / len(steps)
            x_positions = {
                step: left + slot * (index + 0.5)
                for index, step in enumerate(steps)
            }
            bar_width = max(4, min(36, slot * 0.72))

        for step in steps:
            counter = by_stage.get((label, step))
            x = x_positions[step]
            draw.line((x, bottom, x, bottom + 5), fill="black", width=1)
            step_text = str(step)
            text_width = draw.textbbox((0, 0), step_text, font=small)[2]
            draw.text(
                (x - text_width / 2, bottom + 9),
                step_text,
                fill="#333333",
                font=small,
            )
            if not counter:
                continue
            total = sum(counter.values())
            fractions = [
                counter[0] / total,
                sum(counter[k] for k in range(1, group_size)) / total,
                counter[group_size] / total,
            ]
            cumulative = 0.0
            for fraction, (_, color) in zip(fractions, categories):
                y_bottom = bottom - (bottom - top) * cumulative
                cumulative += fraction
                y_top = bottom - (bottom - top) * cumulative
                draw.rectangle(
                    (x - bar_width / 2, y_top, x + bar_width / 2, y_bottom),
                    fill=color,
                    outline="white",
                )

        x_title = "training step"
        width = draw.textbbox((0, 0), x_title, font=font)[2]
        draw.text(
            ((left + right - width) / 2, bottom + 39),
            x_title,
            fill="black",
            font=font,
        )
        draw.text((8, top - 27), "fraction of prompt groups", fill="black", font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wandb-run", action="append", type=labeled_path, default=[], metavar="LABEL=PATH")
    parser.add_argument("--parquet", action="append", type=labeled_path, default=[], metavar="LABEL=PATH")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--reward-column", default="accuracy_reward")
    parser.add_argument("--parquet-reward-column", default="pass_rate_rewards")
    parser.add_argument("--steps", help="Comma-separated training steps to retain")
    parser.add_argument("--max-inversion-error", type=float, default=1e-3)
    parser.add_argument("--output-prefix", type=Path, default=Path("group_success"))
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--plot-stages", default="pooled", help="Steps and/or pooled")
    parser.add_argument(
        "--stacked-step-plot",
        type=Path,
        help="Stacked all-wrong/mixed/all-correct bars with training step on the x-axis",
    )
    args = parser.parse_args()
    if not args.wandb_run and not args.parquet:
        parser.error("provide --wandb-run and/or --parquet")

    groups = []
    for label, path in args.wandb_run:
        groups += read_wandb(
            label, path, args.group_size, args.reward_column, args.max_inversion_error
        )
    for label, path in args.parquet:
        groups += read_parquet(label, path, args.group_size, args.parquet_reward_column)
    if args.steps:
        selected = {int(value) for value in args.steps.split(",")}
        groups = [group for group in groups if group.step in selected]
    if not groups:
        raise SystemExit("no groups remain after filtering")

    outputs = write_csvs(groups, args.output_prefix, args.group_size)
    print("wrote:", *(str(path) for path in outputs), sep="\n  ")
    if args.plot:
        stages = [
            "pooled" if value.strip() == "pooled" else int(value)
            for value in args.plot_stages.split(",")
        ]
        make_plot(groups, args.group_size, args.plot, stages)
        print(f"  {args.plot}")
    if args.stacked_step_plot:
        make_stacked_step_plot(groups, args.group_size, args.stacked_step_plot)
        print(f"  {args.stacked_step_plot}")


if __name__ == "__main__":
    main()
