#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import subprocess
from fnmatch import fnmatch
from math import sqrt
from typing import List

import torch
from transformers import TrainerCallback
from transformers.trainer_callback import TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from .evaluation import run_benchmark_jobs
from .hub import push_to_hub_revision


def is_slurm_available() -> bool:
    # returns true if a slurm queueing system is available
    try:
        subprocess.run(["sinfo"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except FileNotFoundError:
        return False


class DummyConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class PushToHubRevisionCallback(TrainerCallback):
    def __init__(self, model_config) -> None:
        self.model_config = model_config

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.is_world_process_zero:
            global_step = state.global_step

            # WARNING: if you use dataclasses.replace(args, ...) the accelerator dist state will be broken, so I do this workaround
            # Also if you instantiate a new SFTConfig, the accelerator dist state will be broken
            dummy_config = DummyConfig(
                hub_model_id=args.hub_model_id,
                hub_model_revision=f"{args.hub_model_revision}-step-{global_step:09d}",
                output_dir=f"{args.output_dir}/checkpoint-{global_step}",
                system_prompt=args.system_prompt,
            )

            future = push_to_hub_revision(
                dummy_config, extra_ignore_patterns=["*.pt"]
            )  # don't push the optimizer states

            if is_slurm_available():
                dummy_config.benchmarks = args.benchmarks

                def run_benchmark_callback(_):
                    print(f"Checkpoint {global_step} pushed to hub.")
                    run_benchmark_jobs(dummy_config, self.model_config)

                future.add_done_callback(run_benchmark_callback)


class ParameterDeltaCallback(TrainerCallback):
    def __init__(self, train_config) -> None:
        self.include_patterns = list(getattr(train_config, "param_delta_include_patterns", []) or [])
        self.exclude_patterns = list(getattr(train_config, "param_delta_exclude_patterns", []) or [])
        self.trainable_only = getattr(train_config, "param_delta_trainable_only", True)
        self.log_prefix = getattr(train_config, "param_delta_log_prefix", "param_delta")

        self._tracked_params = []
        self._previous_step_snapshot = []
        self._last_log_snapshot = []
        self._step_delta_norms = []
        self._step_delta_relative_norms = []

    def _pattern_matches(self, name: str, pattern: str) -> bool:
        return fnmatch(name, pattern) or pattern in name

    def _select_parameters(self, model):
        tracked_params = []
        for name, param in model.named_parameters():
            if self.trainable_only and not param.requires_grad:
                continue
            if self.include_patterns and not any(self._pattern_matches(name, p) for p in self.include_patterns):
                continue
            if self.exclude_patterns and any(self._pattern_matches(name, p) for p in self.exclude_patterns):
                continue
            tracked_params.append((name, param))

        if not tracked_params:
            include = ", ".join(self.include_patterns) if self.include_patterns else "<all trainable parameters>"
            exclude = ", ".join(self.exclude_patterns) if self.exclude_patterns else "<none>"
            raise ValueError(
                "ParameterDeltaCallback did not match any parameters. "
                f"include_patterns={include}; exclude_patterns={exclude}; trainable_only={self.trainable_only}"
            )

        self._tracked_params = tracked_params

    def _clone_current_parameters(self):
        return [param.detach().clone() for _, param in self._tracked_params]

    def _copy_current_parameters_to(self, snapshots):
        for snapshot, (_, param) in zip(snapshots, self._tracked_params):
            snapshot.copy_(param.detach())

    def _delta_stats(self, snapshots):
        delta_sq = 0.0
        reference_sq = 0.0
        for snapshot, (_, param) in zip(snapshots, self._tracked_params):
            current = param.detach()
            delta = (current - snapshot).float()
            reference = snapshot.float()
            delta_sq += delta.pow(2).sum().item()
            reference_sq += reference.pow(2).sum().item()
        return delta_sq, reference_sq

    @torch.no_grad()
    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        model = kwargs.get("model")
        if model is None:
            return

        self._select_parameters(model)
        self._previous_step_snapshot = self._clone_current_parameters()
        self._last_log_snapshot = self._clone_current_parameters()
        self._step_delta_norms.clear()
        self._step_delta_relative_norms.clear()

        if state.is_world_process_zero:
            num_tensors = len(self._tracked_params)
            num_parameters = sum(param.numel() for _, param in self._tracked_params)
            print(
                "ParameterDeltaCallback tracking "
                f"{num_tensors} tensors ({num_parameters:,} parameters) "
                f"with include_patterns={self.include_patterns or '<all>'}"
            )

    @torch.no_grad()
    def on_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if not self._tracked_params:
            return

        delta_sq, reference_sq = self._delta_stats(self._previous_step_snapshot)
        delta_norm = sqrt(delta_sq)
        reference_norm = sqrt(reference_sq)
        relative_delta_norm = delta_norm / max(reference_norm, 1e-12)

        self._step_delta_norms.append(delta_norm)
        self._step_delta_relative_norms.append(relative_delta_norm)
        self._copy_current_parameters_to(self._previous_step_snapshot)

    @torch.no_grad()
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        logs = kwargs.get("logs")
        if logs is None or not self._tracked_params or not self._step_delta_norms:
            return

        window_delta_sq, window_reference_sq = self._delta_stats(self._last_log_snapshot)
        window_delta_norm = sqrt(window_delta_sq)
        window_reference_norm = sqrt(window_reference_sq)

        prefix = self.log_prefix
        metrics = {
            f"{prefix}/step_mean_norm": sum(self._step_delta_norms) / len(self._step_delta_norms),
            f"{prefix}/step_mean_relative_norm": sum(self._step_delta_relative_norms)
            / len(self._step_delta_relative_norms),
            f"{prefix}/window_norm": window_delta_norm,
            f"{prefix}/window_relative_norm": window_delta_norm / max(window_reference_norm, 1e-12),
            f"{prefix}/window_steps": len(self._step_delta_norms),
        }
        logs.update(metrics)
        if state.log_history:
            state.log_history[-1].update(metrics)

        self._step_delta_norms.clear()
        self._step_delta_relative_norms.clear()
        self._copy_current_parameters_to(self._last_log_snapshot)


CALLBACKS = {
    "push_to_hub_revision": PushToHubRevisionCallback,
    "parameter_delta": ParameterDeltaCallback,
}


def get_callbacks(train_config, model_config) -> List[TrainerCallback]:
    callbacks = []
    for callback_name in train_config.callbacks:
        if callback_name not in CALLBACKS:
            raise ValueError(f"Callback {callback_name} not found in CALLBACKS.")
        if callback_name == "parameter_delta":
            callbacks.append(CALLBACKS[callback_name](train_config))
        else:
            callbacks.append(CALLBACKS[callback_name](model_config))

    return callbacks


def move_parameter_delta_callback_before_reporting(trainer) -> None:
    callbacks = trainer.callback_handler.callbacks
    parameter_delta_idx = next(
        (idx for idx, callback in enumerate(callbacks) if isinstance(callback, ParameterDeltaCallback)),
        None,
    )
    if parameter_delta_idx is None:
        return

    reporting_idx = next(
        (
            idx
            for idx, callback in enumerate(callbacks)
            if callback.__class__.__name__ in {"WandbCallback", "TensorBoardCallback", "MLflowCallback"}
        ),
        None,
    )
    if reporting_idx is None or parameter_delta_idx < reporting_idx:
        return

    callback = callbacks.pop(parameter_delta_idx)
    callbacks.insert(reporting_idx, callback)
