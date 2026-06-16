#!/usr/bin/env python3
"""Select the best checkpoint on MATH500 and evaluate it on math benchmarks.

This script is intentionally self-contained: it loads HF datasets, generates
multiple samples with vLLM, scores them with ``open_r1.rewards.accuracy_reward``,
computes mean@n and pass@k, and optionally logs all metrics to W&B.
"""

import argparse
import gc
import json
import math
import os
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


PROMPT_COLUMNS = ("prompt", "question", "problem", "input", "text")
SOLUTION_COLUMNS = ("solution", "answer", "final_answer", "target", "label", "output")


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


def pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    if num_samples - num_correct < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(num_samples - num_correct + 1, num_samples + 1)))


def compute_metrics(
    bool_matrix: np.ndarray,
    ks: list[int],
    token_lengths: Optional[list[list[int]]] = None,
    char_lengths: Optional[list[list[int]]] = None,
) -> dict[str, float]:
    num_examples, num_generations = bool_matrix.shape
    metrics = {f"mean@{num_generations}": float(bool_matrix.mean())}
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
    return metrics


def save_eval_artifacts(
    output_dir: Path,
    dataset_name: str,
    model_path: Path,
    prompts: list[str],
    solutions: list[str],
    generations: list[list[str]],
    rewards: list[list[Optional[float]]],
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
    for prompt, solution, generation_row, reward_row, token_length_row, char_length_row in zip(
        prompts, solutions, generations, rewards, token_lengths, char_lengths
    ):
        rows.append(
            {
                "prompt": prompt,
                "solution": solution,
                "pass_rate_generations": generation_row,
                "pass_rate_rewards": reward_row,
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
    metrics = compute_metrics(bool_matrix, pass_ks, token_lengths=token_lengths, char_lengths=char_lengths)
    metadata = {
        **dataset_info,
        "model_path": str(model_path),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": max_new_tokens,
        "num_generations": num_generations,
        "reward_threshold": args.reward_threshold,
        "length_metrics": ["mean_completion_tokens", "mean_completion_chars"],
    }
    parquet_path = save_eval_artifacts(
        output_dir=output_dir,
        dataset_name=spec.name,
        model_path=model_path,
        prompts=prompt_texts,
        solutions=solutions,
        generations=generations,
        rewards=rewards,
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


def log_wandb(prefix: str, result: EvalResult) -> None:
    wandb.log({f"{prefix}/{result.dataset}/{key}": value for key, value in result.metrics.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Directory containing checkpoint-* folders, or one model path.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection-samples", type=int, default=2, choices=[1, 2])
    parser.add_argument("--selection-limit", type=int, default=None, help="Optional cap for checkpoint selection debugging.")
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
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--dataset", action="append", default=[], help="Override default dataset, e.g. aime24=org/repo:test")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run", default=None, help="Human-readable W&B run name. This alone does not resume an existing run.")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-id", default=None, help="W&B run id to resume, e.g. the id from /runs/<id>.")
    parser.add_argument("--wandb-resume", default="allow", choices=["allow", "must", "never", "auto"], help="W&B resume mode used with --wandb-id.")
    args = parser.parse_args()

    if args.no_system_prompt:
        args.system_prompt = None
    if args.max_new_tokens is not None:
        args.selection_max_new_tokens = args.max_new_tokens
        args.final_max_new_tokens = args.max_new_tokens

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_map = {**DEFAULT_DATASETS, **parse_dataset_overrides(args.dataset)}
    specs = {name: parse_dataset_spec(name, raw) for name, raw in dataset_map.items()}
    checkpoints = discover_checkpoints(Path(args.model_dir))
    print(f"Found {len(checkpoints)} checkpoint(s): {[path.name for path in checkpoints]}")

    run = None
    if args.wandb_project:
        init_kwargs = {
            "project": args.wandb_project,
            "name": args.wandb_run,
            "group": args.wandb_group,
            "config": {**vars(args), "datasets": dataset_map, "checkpoints": [str(path) for path in checkpoints]},
        }
        if args.wandb_id:
            init_kwargs["id"] = args.wandb_id
            init_kwargs["resume"] = args.wandb_resume
        run = wandb.init(**init_kwargs)

    all_results: list[EvalResult] = []
    try:
        selection_results = []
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
                wandb.log({"selection/checkpoint_mean_accuracy": result.metrics[f"mean@{args.selection_samples}"]})

        best = max(selection_results, key=lambda result: result.metrics[f"mean@{args.selection_samples}"])
        best_checkpoint = Path(best.model_path)
        print(f"Selected {best_checkpoint} with MATH500 mean@{args.selection_samples}={best.metrics[f'mean@{args.selection_samples}']:.4f}")
        if run:
            wandb.summary["best_checkpoint"] = str(best_checkpoint)
            wandb.summary[f"best_selection_mean@{args.selection_samples}"] = best.metrics[f"mean@{args.selection_samples}"]

        final_plan = {
            "aime24": (32, [1, 2, 4, 8, 16]),
            "aime25": (32, [1, 2, 4, 8, 16]),
            "amc23": (32, [1, 2, 4, 8, 16]),
            "math500": (4, [1, 2, 4]),
            "minerva": (4, [1, 2, 4]),
            "olympiad": (4, [1, 2, 4]),
        }
        for dataset_name, (num_generations, pass_ks) in final_plan.items():
            result = evaluate_dataset(
                model_path=best_checkpoint,
                spec=specs[dataset_name],
                output_dir=output_dir / "final",
                num_generations=num_generations,
                pass_ks=pass_ks,
                args=args,
                max_new_tokens=args.final_max_new_tokens,
            )
            all_results.append(result)
            if run:
                log_wandb("final", result)
                for key, value in result.metrics.items():
                    wandb.summary[f"final/{dataset_name}/{key}"] = value
    finally:
        if run:
            wandb.finish()

    summary = {
        "best_checkpoint": best.model_path,
        "selection_metric": f"mean@{args.selection_samples}",
        "selection_score": best.metrics[f"mean@{args.selection_samples}"],
        "results": [asdict(result) for result in all_results],
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
