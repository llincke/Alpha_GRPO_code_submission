# Alpha-GRPO

This repository contains the code and experiment configurations for Alpha-GRPO, a family of reward-normalization variants for Group Relative Policy Optimization (GRPO). It is prepared as an anonymous research artifact.

The implementation is based on [Hugging Face Open-R1](https://github.com/huggingface/open-r1), with the training stack adapted to use a project-local extension of TRL's GRPO trainer. The retained Open-R1 code provides dataset loading, reward functions, training utilities, and evaluation infrastructure.

## Method overview

For each prompt group, Alpha-GRPO scales the centered reward by a configurable power of the within-group reward standard deviation:

```text
advantage = (reward - group_mean) / (group_std + 1e-4) ** (2 - 2 * alpha)
```

The supplied configurations include:

- GRPO-style standard-deviation scaling (`alpha = 0.5`).
- Dr. GRPO without reward standard-deviation scaling.
- Constant Alpha-GRPO variants (`alpha = 0` and `alpha = 0.25`).
- Alpha schedules from `0` to `1`, using either a linear or cosine schedule.

## Repository layout

```text
src/open_r1/                 Training entry points and Open-R1 utilities
src/open_r1/trl/             Project-local modified GRPO trainer and config
recipes/Qwen2.5-3B/          Qwen2.5-3B paper configurations
recipes/Qwen2.5-1.5B/        Qwen2.5-1.5B paper configurations
recipes/Qwen2.5-Math-1.5B/   Qwen2.5-Math-1.5B paper configurations
recipes/accelerate_configs/  Accelerate and DeepSpeed launch configurations
scripts/eval/                Selected-checkpoint benchmark evaluation
tests/                       Unit and smoke tests
```

## Installation

The training stack expects Python 3.11 and CUDA 12.4. Verify the CUDA version before installation:

```shell
nvcc --version
```

The complete setup can be run through the inherited Open-R1 convenience target:

```shell
make install
```

Create a virtual environment with `uv`:

```shell
uv venv openr1 --python 3.11
source openr1/bin/activate
uv pip install --upgrade pip
```

Install the versions of vLLM, PyTorch, and FlashAttention used by this codebase:

```shell
uv pip install vllm==0.8.5.post1
uv pip install setuptools
uv pip install flash-attn --no-build-isolation
```

The vLLM wheel installs PyTorch 2.6.0. Install the repository and its development dependencies:

```shell
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e ".[dev]"
```

Authentication is only needed when downloading gated models or logging to Weights & Biases:

```shell
huggingface-cli login
wandb login
```

Git LFS is needed only when pulling or publishing LFS-backed model or dataset artifacts:

```shell
git-lfs --version
```

No manual modification of the installed `trl` package is required. The Alpha-GRPO implementation is installed from `src/open_r1/trl/` and imported directly by `src/open_r1/grpo.py`.

## Training

The provided recipes use colocated vLLM generation. A typical launch is:

```shell
CONFIG=recipes/Qwen2.5-3B/alpha_grpo/config_alpha0.25.yaml

ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config "$CONFIG"
```

To run the standard GRPO baseline:

```shell
ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config recipes/Qwen2.5-3B/grpo/config_grpo.yaml
```

The Qwen2.5-1.5B and Qwen2.5-Math-1.5B recipes use the same command structure:

```shell
ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config recipes/Qwen2.5-Math-1.5B/alpha_grpo/config_alpha01linear.yaml
```

Configuration values can be overridden from the command line. For example, to disable W&B and choose a different output directory:

```shell
accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config recipes/Qwen2.5-3B/grpo/config_grpo.yaml \
  --report_to none \
  --output_dir outputs/local-smoke-test
```

The recipes were designed for multi-GPU training. When changing the number of processes, adjust `per_device_train_batch_size`, `gradient_accumulation_steps`, and `steps_per_generation` while keeping the effective generation batch divisible by `num_generations`.

See [recipes/README.md](recipes/README.md) for the complete configuration matrix.

## Evaluation

During training, checkpoints are evaluated on the separate validation dataset configured by each recipe. Select the checkpoint with the highest validation reward, then evaluate that fixed checkpoint on the final benchmarks:

```shell
python scripts/eval/evaluate_checkpoints.py \
  --checkpoint outputs/qwen2.5-3b/alpha-grpo-0.25/checkpoint-STEP \
  --output-dir results/qwen2.5-3b/alpha-grpo-0.25 \
  --eval-datasets math500 aime24 \
  --mean-metrics raw grpo alpha0.25 alpha0
```

The evaluation script does not select a checkpoint on the final benchmarks. Use `--limit` for a small evaluation smoke test and `--dataset-samples NAME=N` to override the number of generations for an individual benchmark.

## Modified TRL implementation

The files in `src/open_r1/trl/` are derived from TRL 0.18.0 and include the changes required by these experiments:

- Independent generation counts for training and evaluation.
- Configurable reward-scaling exponent `reward_scale_alpha`.
- Constant, linear, and cosine alpha schedules.
- Optional group-mean weighting variants used in exploratory experiments.
- Evaluation sampling parameters and unique-prompt logging support.

`src/open_r1/configs.py` extends the project-local `GRPOConfig`, and `src/open_r1/grpo.py` imports the project-local `GRPOTrainer`. This keeps the changes reviewable and reproducible while still using TRL 0.18.0 for the unchanged utilities.

## Reproducibility notes

- Model checkpoints and datasets are downloaded from the identifiers in each YAML recipe and are not included in this repository.
- Training outputs, W&B logs, caches, and virtual environments are intentionally excluded by `.gitignore`.
- All supplied paper recipes specify the dataset, optimizer settings, generation parameters, seed, output location, and evaluation cadence.
- W&B logging is optional and does not affect the optimization algorithm.

## Upstream attribution

This codebase is derived from [Open-R1](https://github.com/huggingface/open-r1), originally released by the Hugging Face team under the Apache License 2.0. The experiment branch starts from Open-R1 commit [`0e06249`](https://github.com/huggingface/open-r1/commit/0e06249d1caa3c1d27a93e590929531291c9c493). The preserved source headers identify files originating from Open-R1 and TRL. Modifications specific to Alpha-GRPO are contained in the local trainer/config implementation and the experiment recipes.

## License

The repository is distributed under the [Apache License 2.0](LICENSE).
