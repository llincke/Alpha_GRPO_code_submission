#!/usr/bin/env python3
"""Evaluate one checkpoint with mean@k objectives.

This is the direct-checkpoint counterpart to ``evaluate_checkpoints.py``.  It
does not do checkpoint selection; it samples each benchmark once and records a
single mean@k metric for the requested number of samples.  The mean can be
computed on the original reward estimate or on a transformed reward estimate,
for example the GRPO-style arcsin surrogate.
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import wandb

from evaluate_checkpoints import (
    DEFAULT_DATASETS,
    DEFAULT_SYSTEM_PROMPT,
    EvalResult,
    generate_and_score,
    load_benchmark_dataset,
    parse_dataset_overrides,
    parse_dataset_spec,
)


DEFAULT_SAMPLE_PLAN = {
    "aime24": 32,
    "aime25": 32,
    "amc23": 32,
    "math500": 16,
    "minerva": 16,
    "olympiad": 16,
}


def bernstein_smoothed_arcsin(values: np.ndarray, group_size: int, normalize: bool = False) -> np.ndarray:
    if group_size < 2:
        raise ValueError("Bernstein-smoothed transform requires group_size >= 2")
    from scipy.special import betainc

    clipped = np.clip(values, 0.0, 1.0)
    transformed = np.zeros_like(clipped, dtype=float)
    normalizer = 0.0
    for s in range(group_size - 1):
        a = s + 1
        b = group_size - 1 - s
        grid_rho = a / group_size
        weight = 1.0 / np.sqrt(grid_rho * (1.0 - grid_rho))
        transformed += weight * betainc(a, b, clipped)
        normalizer += weight
    transformed = transformed / group_size
    if normalize:
        transformed = transformed / (normalizer / group_size)
    return transformed


def transform_objective(values: np.ndarray, transform: str, group_size: Optional[int] = None) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    if transform == "identity":
        return values
    if transform == "arcsin":
        return 2.0 * np.arcsin(np.sqrt(clipped))
    if transform == "arcsin-normalized":
        return (2.0 / math.pi) * np.arcsin(np.sqrt(clipped))
    if transform in {"bernstein", "bernstein-normalized"}:
        if group_size is None:
            raise ValueError("Bernstein-smoothed transform requires group_size")
        return bernstein_smoothed_arcsin(clipped, group_size=group_size, normalize=transform.endswith("-normalized"))
    raise ValueError(f"Unknown reward transform: {transform}")


def rewards_to_matrix(rewards: list[list[Optional[float]]], missing_reward: float) -> np.ndarray:
    return np.asarray(
        [[missing_reward if reward is None else float(reward) for reward in row] for row in rewards],
        dtype=float,
    )


def metric_suffix(transform: str) -> str:
    return transform.replace("-", "_")


def compute_mean_metrics(
    rewards: list[list[Optional[float]]],
    reward_transforms: list[str],
    missing_reward: float,
    log_raw_mean: bool,
) -> tuple[dict[str, float], list[float], dict[str, list[float]]]:
    reward_matrix = rewards_to_matrix(rewards, missing_reward=missing_reward)
    _, num_generations = reward_matrix.shape
    sample_means = reward_matrix.mean(axis=1)

    metrics = {}
    objective_values_by_transform = {}
    for reward_transform in reward_transforms:
        objective_values = transform_objective(sample_means, reward_transform, group_size=num_generations)
        objective_values_by_transform[reward_transform] = objective_values.tolist()
        metrics[f"surrogate_mean_{metric_suffix(reward_transform)}@{num_generations}"] = float(np.mean(objective_values))

    if log_raw_mean:
        metrics[f"raw_mean@{num_generations}"] = float(np.mean(sample_means))
    return metrics, sample_means.tolist(), objective_values_by_transform


def save_eval_artifacts(
    output_dir: Path,
    dataset_name: str,
    model_path: Path,
    prompts: list[str],
    solutions: list[str],
    generations: list[list[str]],
    rewards: list[list[Optional[float]]],
    reward_sample_means: list[float],
    objective_values_by_transform: dict[str, list[float]],
    token_lengths: list[list[int]],
    char_lengths: list[list[int]],
    metrics: dict[str, float],
    metadata: dict[str, object],
) -> str:
    dataset_dir = output_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    safe_model_name = model_path.name.replace("/", "_")
    parquet_path = dataset_dir / f"{safe_model_name}.parquet"
    json_path = dataset_dir / f"{safe_model_name}.json"

    rows = []
    for row_idx, (
        prompt,
        solution,
        generation_row,
        reward_row,
        reward_sample_mean,
        token_length_row,
        char_length_row,
    ) in enumerate(zip(
        prompts,
        solutions,
        generations,
        rewards,
        reward_sample_means,
        token_lengths,
        char_lengths,
    )):
        rows.append(
            {
                "prompt": prompt,
                "solution": solution,
                "pass_rate_generations": generation_row,
                "pass_rate_rewards": reward_row,
                "reward_sample_mean": reward_sample_mean,
                "surrogate_rewards": {
                    transform: values[row_idx] for transform, values in objective_values_by_transform.items()
                },
                "completion_token_lengths": token_length_row,
                "completion_char_lengths": char_length_row,
            }
        )

    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    with json_path.open("w") as handle:
        json.dump({"metrics": metrics, "metadata": metadata}, handle, indent=2)
    return str(parquet_path)


def evaluate_dataset(
    model_path: Path,
    spec,
    output_dir: Path,
    args: argparse.Namespace,
    num_samples: int,
) -> EvalResult:
    prompts, solutions, dataset_info = load_benchmark_dataset(spec, limit=args.limit)
    prompt_texts, generations, rewards, token_lengths, char_lengths = generate_and_score(
        model_path=model_path,
        prompts=prompts,
        solutions=solutions,
        num_generations=num_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        system_prompt=args.system_prompt,
    )
    metrics, reward_sample_means, objective_values_by_transform = compute_mean_metrics(
        rewards=rewards,
        reward_transforms=args.reward_transforms,
        missing_reward=args.missing_reward,
        log_raw_mean=args.log_raw_mean,
    )
    metadata = {
        **dataset_info,
        "model_path": str(model_path),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "num_samples": num_samples,
        "base_reward_metric": "accuracy",
        "reward_transforms": args.reward_transforms,
        "missing_reward": args.missing_reward,
        "headline_metrics": [f"surrogate_mean_{metric_suffix(transform)}@{num_samples}" for transform in args.reward_transforms],
    }
    parquet_path = save_eval_artifacts(
        output_dir=output_dir,
        dataset_name=spec.name,
        model_path=model_path,
        prompts=prompt_texts,
        solutions=solutions,
        generations=generations,
        rewards=rewards,
        reward_sample_means=reward_sample_means,
        objective_values_by_transform=objective_values_by_transform,
        token_lengths=token_lengths,
        char_lengths=char_lengths,
        metrics=metrics,
        metadata=metadata,
    )
    return EvalResult(
        dataset=spec.name,
        model_path=str(model_path),
        num_examples=len(prompts),
        num_generations=num_samples,
        metrics=metrics,
        parquet_path=parquet_path,
    )


def parse_dataset_sample_overrides(values: list[str]) -> dict[str, int]:
    overrides = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset sample override must be NAME=K, got {value!r}")
        name, raw_samples = value.split("=", 1)
        overrides[name.strip().lower()] = int(raw_samples)
    return overrides


def log_wandb(prefix: str, result: EvalResult) -> None:
    wandb.log({f"{prefix}/{result.dataset}/{key}": value for key, value in result.metrics.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Checkpoint/model path to evaluate directly.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=None, help="Optional global override for generations used for mean@k.")
    parser.add_argument("--dataset-samples", action="append", default=[], help="Override per-dataset samples, e.g. aime24=32")
    parser.add_argument("--eval-datasets", nargs="+", default=list(DEFAULT_DATASETS), help="Dataset keys to evaluate.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-dataset cap for debugging.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument(
        "--reward-transforms",
        nargs="+",
        default=["identity"],
        choices=["identity", "arcsin", "arcsin-normalized", "bernstein", "bernstein-normalized"],
        help="Surrogate transforms applied to each problem's empirical mean reward before averaging.",
    )
    parser.add_argument("--log-raw-mean", action="store_true", help="Also log raw_mean@k metrics.")
    parser.add_argument("--missing-reward", type=float, default=0.0, help="Value used when scoring a generation fails.")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--dataset", action="append", default=[], help="Override default dataset, e.g. aime24=org/repo:test")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run", default=None, help="Human-readable W&B run name.")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-id", default=None, help="W&B run id to resume, e.g. the id from /runs/<id>.")
    parser.add_argument("--wandb-resume", default="allow", choices=["allow", "must", "never", "auto"])
    args = parser.parse_args()

    if args.no_system_prompt:
        args.system_prompt = None

    model_path = Path(args.checkpoint)
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint/model path does not exist: {model_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_map = {**DEFAULT_DATASETS, **parse_dataset_overrides(args.dataset)}
    unknown_datasets = sorted(set(args.eval_datasets) - set(dataset_map))
    if unknown_datasets:
        raise ValueError(f"Unknown dataset key(s): {unknown_datasets}. Known keys: {sorted(dataset_map)}")
    specs = {name: parse_dataset_spec(name, dataset_map[name]) for name in args.eval_datasets}
    sample_plan = {
        name: (args.num_samples if args.num_samples is not None else DEFAULT_SAMPLE_PLAN.get(name, 16))
        for name in args.eval_datasets
    }
    sample_plan.update(parse_dataset_sample_overrides(args.dataset_samples))

    run = None
    if args.wandb_project:
        init_kwargs = {
            "project": args.wandb_project,
            "name": args.wandb_run,
            "group": args.wandb_group,
            "config": {**vars(args), "datasets": {name: dataset_map[name] for name in args.eval_datasets}, "sample_plan": sample_plan},
        }
        if args.wandb_id:
            init_kwargs["id"] = args.wandb_id
            init_kwargs["resume"] = args.wandb_resume
        run = wandb.init(**init_kwargs)

    all_results: list[EvalResult] = []
    try:
        for dataset_name, spec in specs.items():
            result = evaluate_dataset(
                model_path=model_path,
                spec=spec,
                output_dir=output_dir,
                args=args,
                num_samples=sample_plan[dataset_name],
            )
            all_results.append(result)
            if run:
                log_wandb("eval", result)
                for key, value in result.metrics.items():
                    wandb.summary[f"eval/{dataset_name}/{key}"] = value
    finally:
        if run:
            wandb.finish()

    summary = {
        "checkpoint": str(model_path),
        "base_reward_metric": "accuracy",
        "reward_transforms": args.reward_transforms,
        "sample_plan": sample_plan,
        "headline_metrics": "per_dataset_surrogate_mean_<transform>@k",
        "results": [asdict(result) for result in all_results],
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
