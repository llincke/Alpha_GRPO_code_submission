#!/usr/bin/env python3
"""Evaluate math benchmarks, optionally selecting the best checkpoint first.

This script is intentionally self-contained: it loads HF datasets, generates
multiple samples with vLLM, scores them with ``open_r1.rewards.accuracy_reward``,
computes requested mean@n objectives and optional pass@k, and optionally logs all
metrics to W&B.
"""

import argparse
import gc
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import wandb
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from open_r1.rewards import accuracy_reward


DEFAULT_SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

# DEFAULT_SYSTEM_PROMPT = (
#     "You are a helpful AI Assistant that provides well-reasoned and detailed responses. "
#     "You first think about the reasoning process as an internal monologue and then provide "
#     "the user with the answer. Respond in the following format: <think>\n...\n</think>\n"
#     "<answer>\n...\n</answer>"
# )


DEFAULT_DATASETS = {
    "aime24": "HuggingFaceH4/aime_2024:train",
    "aime25": "yentinglin/aime_2025:train",
    "amc23": "knoveleng/AMC-23:train",
    "math500": "HuggingFaceH4/MATH-500:test",
    "minerva": "knoveleng/Minerva-Math:train",
    "olympiad": "knoveleng/OlympiadBench:train",
}

DEFAULT_FINAL_PLAN = {
    "aime24": (64, [1, 2, 4, 8, 16]),
    "aime25": (64, [1, 2, 4, 8, 16]),
    "amc23": (64, [1, 2, 4, 8, 16]),
    "math500": (16, [1, 2, 4, 8]),
    "minerva": (16, [1, 2, 4, 8]),
    "olympiad": (16, [1, 2, 4, 8]),
}

PROMPT_COLUMNS = ("prompt", "question", "problem", "input", "text")
SOLUTION_COLUMNS = ("solution", "answer", "final_answer", "target", "label", "output")
MEAN_METRICS = ("raw", "grpo", "grpo_G", "alpha0.25", "alpha0.25_G", "alpha0", "alpha0_G", "softmin")


@dataclass
class DatasetSpec:
    name: str
    path: str
    split: str
    config: Optional[str] = None


@dataclass
class EvalResult:
    dataset: str
    model_path: str
    num_examples: int
    num_generations: int
    metrics: dict[str, float]
    parquet_path: str


def parse_dataset_spec(name: str, raw: str) -> DatasetSpec:
    """Parse ``path[:split]`` or ``path:config:split``.

    HF dataset IDs commonly contain ``/`` but not ``:``, which keeps the command
    line compact while still allowing dataset configs.
    """
    parts = raw.split(":")
    if len(parts) == 1:
        return DatasetSpec(name=name, path=parts[0], split="test")
    if len(parts) == 2:
        return DatasetSpec(name=name, path=parts[0], split=parts[1])
    if len(parts) == 3:
        return DatasetSpec(name=name, path=parts[0], config=parts[1], split=parts[2])
    raise ValueError(f"Invalid dataset spec for {name!r}: {raw!r}")


def choose_column(columns: list[str], candidates: tuple[str, ...], kind: str) -> str:
    lower_to_original = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    raise ValueError(f"Could not infer {kind} column from columns: {columns}")


def load_benchmark_dataset(spec: DatasetSpec, limit: Optional[int] = None) -> tuple[list[str], list[str], dict[str, str]]:
    kwargs = {"path": spec.path, "split": spec.split}
    if spec.config:
        kwargs["name"] = spec.config
    dataset = load_dataset(**kwargs)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    prompt_col = choose_column(dataset.column_names, PROMPT_COLUMNS, "prompt")
    solution_col = choose_column(dataset.column_names, SOLUTION_COLUMNS, "solution")
    prompts = [str(row[prompt_col]) for row in dataset]
    solutions = [str(row[solution_col]) for row in dataset]
    info = {
        "dataset_path": spec.path,
        "dataset_config": spec.config or "",
        "dataset_split": spec.split,
        "prompt_column": prompt_col,
        "solution_column": solution_col,
    }
    return prompts, solutions, info


def checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"checkpoint-(\d+)", path.name)
    return (int(match.group(1)) if match else math.inf, path.name)


def discover_checkpoints(model_dir: Path) -> list[Path]:
    checkpoints = sorted(
        [path for path in model_dir.iterdir() if path.is_dir() and path.name.startswith("checkpoint-")],
        key=checkpoint_sort_key,
    )
    return checkpoints or [model_dir]


def apply_chat_template(
    tokenizer: AutoTokenizer,
    prompts: list[str],
    system_prompt: Optional[str],
) -> list[str]:
    messages_prefix = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return [
        tokenizer.apply_chat_template(
            messages_prefix + [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]


def generate_and_score(
    model_path: Path,
    prompts: list[str],
    solutions: list[str],
    num_generations: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    dtype: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    trust_remote_code: bool,
    system_prompt: Optional[str],
) -> tuple[list[str], list[list[str]], list[list[Optional[float]]], list[list[int]], list[list[int]]]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
    formatted_prompts = apply_chat_template(tokenizer, prompts, system_prompt)
    llm = LLM(
        model=str(model_path),
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        n=num_generations,
        max_tokens=max_new_tokens,
        stop_token_ids=[tokenizer.eos_token_id],
    )

    all_prompts: list[str] = []
    all_generations: list[list[str]] = []
    all_rewards: list[list[Optional[float]]] = []
    all_token_lengths: list[list[int]] = []
    all_char_lengths: list[list[int]] = []
    try:
        for start in range(0, len(formatted_prompts), batch_size):
            end = min(start + batch_size, len(formatted_prompts))
            print(f"Generating {model_path.name}: prompts {start}-{end - 1} with n={num_generations}")
            outputs = llm.generate(formatted_prompts[start:end], sampling_params=sampling, use_tqdm=False)
            for output, solution in zip(outputs, solutions[start:end]):
                generations = [completion.text for completion in output.outputs]
                token_lengths = [
                    len(getattr(completion, "token_ids", None) or tokenizer.encode(completion.text, add_special_tokens=False))
                    for completion in output.outputs
                ]
                char_lengths = [len(generation) for generation in generations]
                completions = [[{"content": generation}] for generation in generations]
                try:
                    rewards = accuracy_reward(completions, solution=[solution] * len(generations))
                except Exception as exc:
                    print(f"Scoring failed for one prompt: {exc}")
                    rewards = [None] * len(generations)
                all_prompts.append(output.prompt)
                all_generations.append(generations)
                all_rewards.append(rewards)
                all_token_lengths.append(token_lengths)
                all_char_lengths.append(char_lengths)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_prompts, all_generations, all_rewards, all_token_lengths, all_char_lengths


def rewards_to_bool_matrix(rewards: list[list[Optional[float]]], threshold: float) -> np.ndarray:
    matrix = []
    for row in rewards:
        matrix.append([False if reward is None else float(reward) >= threshold for reward in row])
    return np.asarray(matrix, dtype=bool)


def rewards_to_matrix(rewards: list[list[Optional[float]]], missing_reward: float) -> np.ndarray:
    return np.asarray(
        [[missing_reward if reward is None else float(reward) for reward in row] for row in rewards],
        dtype=float,
    )


def pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    if num_samples - num_correct < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(num_samples - num_correct + 1, num_samples + 1)))


def bernstein_smoothed_surrogate(values: np.ndarray, group_size: int, metric: str) -> np.ndarray:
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
        if metric == "grpo_G":
            weight = 1.0 / np.sqrt(grid_rho * (1.0 - grid_rho))
        elif metric == "alpha0.25_G":
            weight = 1.0 / ((grid_rho * (1.0 - grid_rho)) ** 0.75)
        elif metric == "alpha0_G":
            weight = 1.0 / (grid_rho * (1.0 - grid_rho))
        else:
            raise ValueError(f"Unknown Bernstein-smoothed metric: {metric}")
        transformed += weight * betainc(a, b, clipped)
        normalizer += weight
    return (transformed / group_size) / (normalizer / group_size)


def transform_mean_objective(values: np.ndarray, metric: str, group_size: int) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    finite_clipped = np.clip(values, 1e-12, 1.0 - 1e-12)
    if metric == "raw":
        return values
    if metric == "grpo":
        return (2.0 / math.pi) * np.arcsin(np.sqrt(clipped))
    if metric == "grpo_G":
        return bernstein_smoothed_surrogate(clipped, group_size=group_size, metric=metric)
    if metric == "alpha0.25":
        from scipy.special import betainc

        return betainc(0.25, 0.25, clipped)
    if metric == "alpha0.25_G":
        return bernstein_smoothed_surrogate(clipped, group_size=group_size, metric=metric)
    if metric == "alpha0":
        return np.log(finite_clipped / (1.0 - finite_clipped))
    if metric == "alpha0_G":
        return bernstein_smoothed_surrogate(clipped, group_size=group_size, metric=metric)
    raise ValueError(f"Unknown mean metric: {metric}")


def softmin_mean_objective(values: np.ndarray, beta: float) -> float:
    if beta <= 0.0:
        raise ValueError("softmin beta must be > 0")
    scaled = -np.asarray(values, dtype=float) / beta
    max_scaled = np.max(scaled)
    log_mean_exp = max_scaled + np.log(np.mean(np.exp(scaled - max_scaled)))
    return float(-beta * log_mean_exp)


def mean_metric_key(metric: str, num_generations: int) -> str:
    if metric == "raw":
        return f"mean@{num_generations}"
    return f"mean_{metric}@{num_generations}"


def compute_mean_metrics(
    rewards: list[list[Optional[float]]],
    mean_metrics: list[str],
    missing_reward: float,
    softmin_beta: float,
) -> tuple[dict[str, float], list[float], dict[str, list[float]]]:
    reward_matrix = rewards_to_matrix(rewards, missing_reward=missing_reward)
    _, num_generations = reward_matrix.shape
    sample_means = reward_matrix.mean(axis=1)

    metrics = {}
    objective_values_by_metric = {}
    for metric in mean_metrics:
        if metric == "softmin":
            metrics[mean_metric_key(metric, num_generations)] = softmin_mean_objective(
                sample_means, beta=softmin_beta
            )
            continue
        objective_values = transform_mean_objective(sample_means, metric, group_size=num_generations)
        objective_values_by_metric[metric] = objective_values.tolist()
        metrics[mean_metric_key(metric, num_generations)] = float(np.mean(objective_values))
    return metrics, sample_means.tolist(), objective_values_by_metric


def compute_metrics(
    rewards: list[list[Optional[float]]],
    mean_metrics: list[str],
    missing_reward: float,
    softmin_beta: float,
    bool_matrix: np.ndarray,
    ks: list[int],
    token_lengths: Optional[list[list[int]]] = None,
    char_lengths: Optional[list[list[int]]] = None,
) -> tuple[dict[str, float], list[float], dict[str, list[float]]]:
    num_examples, num_generations = bool_matrix.shape
    metrics, reward_sample_means, objective_values_by_metric = compute_mean_metrics(
        rewards=rewards,
        mean_metrics=mean_metrics,
        missing_reward=missing_reward,
        softmin_beta=softmin_beta,
    )
    if token_lengths is not None:
        metrics["mean_completion_tokens"] = float(np.mean(token_lengths))
    if char_lengths is not None:
        metrics["mean_completion_chars"] = float(np.mean(char_lengths))
    correct_per_problem = bool_matrix.sum(axis=1)
    for k in ks:
        if k > num_generations:
            continue
        metrics[f"pass@{k}"] = float(
            np.mean([pass_at_k(num_generations, int(correct), k) for correct in correct_per_problem])
        )
    metrics["num_examples"] = float(num_examples)
    metrics["num_generations"] = float(num_generations)
    return metrics, reward_sample_means, objective_values_by_metric


def save_eval_artifacts(
    output_dir: Path,
    dataset_name: str,
    model_path: Path,
    prompts: list[str],
    solutions: list[str],
    generations: list[list[str]],
    rewards: list[list[Optional[float]]],
    reward_sample_means: list[float],
    objective_values_by_metric: dict[str, list[float]],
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
    for row_idx, (prompt, solution, generation_row, reward_row, token_length_row, char_length_row) in enumerate(zip(
        prompts, solutions, generations, rewards, token_lengths, char_lengths
    )):
        rows.append(
            {
                "prompt": prompt,
                "solution": solution,
                "pass_rate_generations": generation_row,
                "pass_rate_rewards": reward_row,
                "reward_sample_mean": reward_sample_means[row_idx],
                "surrogate_rewards": {
                    metric: values[row_idx] for metric, values in objective_values_by_metric.items() if metric != "raw"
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
    spec: DatasetSpec,
    output_dir: Path,
    num_generations: int,
    pass_ks: list[int],
    args: argparse.Namespace,
    max_new_tokens: int,
    limit: Optional[int] = None,
) -> EvalResult:
    prompts, solutions, dataset_info = load_benchmark_dataset(spec, limit=limit)
    prompt_texts, generations, rewards, token_lengths, char_lengths = generate_and_score(
        model_path=model_path,
        prompts=prompts,
        solutions=solutions,
        num_generations=num_generations,
        batch_size=args.batch_size,
        max_new_tokens=max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        system_prompt=args.system_prompt,
    )
    bool_matrix = rewards_to_bool_matrix(rewards, threshold=args.reward_threshold)
    metrics, reward_sample_means, objective_values_by_metric = compute_metrics(
        rewards=rewards,
        mean_metrics=args.mean_metrics,
        missing_reward=args.missing_reward,
        softmin_beta=args.softmin_beta,
        bool_matrix=bool_matrix,
        ks=pass_ks if args.pass_at_k else [],
        token_lengths=token_lengths,
        char_lengths=char_lengths,
    )
    metadata = {
        **dataset_info,
        "model_path": str(model_path),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": max_new_tokens,
        "num_generations": num_generations,
        "reward_threshold": args.reward_threshold,
        "missing_reward": args.missing_reward,
        "mean_metrics": args.mean_metrics,
        "softmin_beta": args.softmin_beta,
        "pass_at_k_enabled": args.pass_at_k,
        "pass_ks": pass_ks if args.pass_at_k else [],
        "length_metrics": ["mean_completion_tokens", "mean_completion_chars"],
        "headline_metrics": [mean_metric_key(metric, num_generations) for metric in args.mean_metrics],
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
        objective_values_by_metric=objective_values_by_metric,
        token_lengths=token_lengths,
        char_lengths=char_lengths,
        metrics=metrics,
        metadata=metadata,
    )
    return EvalResult(
        dataset=spec.name,
        model_path=str(model_path),
        num_examples=len(prompts),
        num_generations=num_generations,
        metrics=metrics,
        parquet_path=parquet_path,
    )


def parse_dataset_overrides(values: list[str]) -> dict[str, str]:
    overrides = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset override must be NAME=DATASET[:CONFIG]:SPLIT, got {value!r}")
        name, spec = value.split("=", 1)
        overrides[name.strip().lower()] = spec.strip()
    return overrides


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


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Legacy option: set both selection and final max tokens.")
    parser.add_argument("--selection-max-new-tokens", type=int, default=2048)
    parser.add_argument("--final-max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--reward-threshold", type=float, default=1.0)
    parser.add_argument("--missing-reward", type=float, default=0.0, help="Value used when scoring a generation fails.")
    parser.add_argument(
        "--softmin-beta",
        type=float,
        default=2,
        help="Temperature beta for the softmin mean metric. Must be > 0 when softmin is requested.",
    )
    parser.add_argument(
        "--mean-metrics",
        nargs="+",
        default=["raw"],
        choices=MEAN_METRICS,
        help="Mean metrics to log. grpo/grpo_G are normalized arcsin surrogates; alpha0.25/alpha0.25_G are regularized-beta surrogates; alpha0/alpha0_G are logit surrogates; softmin is a beta-temperature soft minimum over per-prompt mean rewards.",
    )
    parser.add_argument(
        "--pass-at-k",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable all pass@k metrics for the selected evaluation plan.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--dataset", action="append", default=[], help="Override default dataset, e.g. aime24=org/repo:test")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run", default=None, help="Human-readable W&B run name. This alone does not resume an existing run.")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-id", default=None, help="W&B run id to resume, e.g. the id from /runs/<id>.")
    parser.add_argument("--wandb-resume", default="allow", choices=["allow", "must", "never", "auto"], help="W&B resume mode used with --wandb-id.")


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", help="Directory containing checkpoint-* folders. The best checkpoint is selected on MATH500.")
    source.add_argument("--checkpoint", help="Specific checkpoint/model path to evaluate directly, skipping checkpoint selection.")
    add_common_args(parser)
    parser.add_argument("--selection-samples", type=int, default=2, choices=[1, 2])
    parser.add_argument("--selection-limit", type=int, default=None, help="Optional cap for checkpoint selection debugging.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-dataset cap for final/direct evaluation debugging.")
    parser.add_argument("--eval-datasets", nargs="+", default=list(DEFAULT_DATASETS), help="Dataset keys to evaluate in the final/direct pass.")
    parser.add_argument("--num-samples", type=int, default=None, help="Optional global override for final/direct generations.")
    parser.add_argument("--dataset-samples", action="append", default=[], help="Override per-dataset final/direct samples, e.g. aime24=32")
    args = parser.parse_args()

    if args.no_system_prompt:
        args.system_prompt = None
    if args.max_new_tokens is not None:
        args.selection_max_new_tokens = args.max_new_tokens
        args.final_max_new_tokens = args.max_new_tokens
    if "softmin" in args.mean_metrics and args.softmin_beta <= 0.0:
        raise ValueError("--softmin-beta must be > 0 when using --mean-metrics softmin.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_map = {**DEFAULT_DATASETS, **parse_dataset_overrides(args.dataset)}
    unknown_datasets = sorted(set(args.eval_datasets) - set(dataset_map))
    if unknown_datasets:
        raise ValueError(f"Unknown dataset key(s): {unknown_datasets}. Known keys: {sorted(dataset_map)}")
    specs = {name: parse_dataset_spec(name, dataset_map[name]) for name in set(args.eval_datasets) | {"math500"}}
    sample_plan = {
        name: (args.num_samples if args.num_samples is not None else DEFAULT_FINAL_PLAN.get(name, (16, []))[0])
        for name in args.eval_datasets
    }
    sample_plan.update(parse_dataset_sample_overrides(args.dataset_samples))
    pass_plan = {name: DEFAULT_FINAL_PLAN.get(name, (sample_plan[name], []))[1] for name in args.eval_datasets}

    direct_checkpoint = Path(args.checkpoint) if args.checkpoint else None
    checkpoints = [direct_checkpoint] if direct_checkpoint else discover_checkpoints(Path(args.model_dir))
    missing_paths = [path for path in checkpoints if path is not None and not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Checkpoint/model path does not exist: {missing_paths[0]}")
    print(f"Found {len(checkpoints)} checkpoint(s): {[path.name for path in checkpoints if path is not None]}")

    run = None
    if args.wandb_project:
        init_kwargs = {
            "project": args.wandb_project,
            "name": args.wandb_run,
            "group": args.wandb_group,
            "config": {
                **vars(args),
                "datasets": {name: dataset_map[name] for name in args.eval_datasets},
                "checkpoints": [str(path) for path in checkpoints if path is not None],
                "sample_plan": sample_plan,
                "pass_plan": pass_plan if args.pass_at_k else {},
            },
        }
        if args.wandb_id:
            init_kwargs["id"] = args.wandb_id
            init_kwargs["resume"] = args.wandb_resume
        run = wandb.init(**init_kwargs)

    all_results: list[EvalResult] = []
    best: Optional[EvalResult] = None
    best_checkpoint = direct_checkpoint
    selection_metric = mean_metric_key("raw", args.selection_samples)
    original_mean_metrics = list(args.mean_metrics)
    try:
        if direct_checkpoint is None:
            selection_results = []
            args.mean_metrics = ["raw"]
            for checkpoint in checkpoints:
                result = evaluate_dataset(
                    model_path=checkpoint,
                    spec=specs["math500"],
                    output_dir=output_dir / "selection",
                    num_generations=args.selection_samples,
                    pass_ks=[1, 2],
                    args=args,
                    max_new_tokens=args.selection_max_new_tokens,
                    limit=args.selection_limit,
                )
                selection_results.append(result)
                all_results.append(result)
                if run:
                    log_wandb("selection", result)
                    wandb.log({"selection/checkpoint_mean_accuracy": result.metrics[selection_metric]})

            best = max(selection_results, key=lambda result: result.metrics[selection_metric])
            best_checkpoint = Path(best.model_path)
            print(f"Selected {best_checkpoint} with MATH500 {selection_metric}={best.metrics[selection_metric]:.4f}")
            if run:
                wandb.summary["best_checkpoint"] = str(best_checkpoint)
                wandb.summary[f"best_selection_{selection_metric}"] = best.metrics[selection_metric]
            args.mean_metrics = original_mean_metrics

        assert best_checkpoint is not None
        final_output_dir = output_dir if direct_checkpoint else output_dir / "final"
        for dataset_name in args.eval_datasets:
            result = evaluate_dataset(
                model_path=best_checkpoint,
                spec=specs[dataset_name],
                output_dir=final_output_dir,
                num_generations=sample_plan[dataset_name],
                pass_ks=pass_plan[dataset_name],
                args=args,
                max_new_tokens=args.final_max_new_tokens,
                limit=args.limit,
            )
            all_results.append(result)
            if run:
                prefix = "eval" if direct_checkpoint else "final"
                log_wandb(prefix, result)
                for key, value in result.metrics.items():
                    wandb.summary[f"{prefix}/{dataset_name}/{key}"] = value
    finally:
        args.mean_metrics = original_mean_metrics
        if run:
            wandb.finish()

    summary = {
        "checkpoint": str(best_checkpoint),
        "best_checkpoint": str(best_checkpoint),
        "selection_metric": None if direct_checkpoint else selection_metric,
        "selection_score": None if best is None else best.metrics[selection_metric],
        "mean_metrics": original_mean_metrics,
        "softmin_beta": args.softmin_beta,
        "pass_at_k_enabled": args.pass_at_k,
        "sample_plan": sample_plan,
        "results": [asdict(result) for result in all_results],
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
