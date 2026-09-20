# Experiment recipes

The YAML files in this directory contain the configurations used for the GRPO, Dr. GRPO, and Alpha-GRPO experiments. They share the schema of `Qwen2.5-3B/grpo/config_grpo.yaml`; only model-specific or algorithm-specific values differ.

## Configuration matrix

| Variant | Qwen2.5-3B | Qwen2.5-1.5B | Qwen2.5-Math-1.5B |
| --- | --- | --- | --- |
| GRPO (`alpha = 0.5`) | `Qwen2.5-3B/grpo/config_grpo.yaml` | `Qwen2.5-1.5B/grpo/config_grpo.yaml` | `Qwen2.5-Math-1.5B/grpo/config_grpo.yaml` |
| Dr. GRPO | `Qwen2.5-3B/drgrpo/config_drgrpo.yaml` | `Qwen2.5-1.5B/drgrpo/config_drgrpo.yaml` | `Qwen2.5-Math-1.5B/drgrpo/config_drgrpo.yaml` |
| Alpha-GRPO (`alpha = 0.25`) | `Qwen2.5-3B/alpha_grpo/config_alpha0.25.yaml` | `Qwen2.5-1.5B/alpha_grpo/config_alpha0.25.yaml` | `Qwen2.5-Math-1.5B/alpha_grpo/config_alpha0.25.yaml` |
| Alpha-GRPO (`alpha = 0`) | `Qwen2.5-3B/alpha_grpo/config_alpha0.yaml` | `Qwen2.5-1.5B/alpha_grpo/config_alpha0.yaml` | `Qwen2.5-Math-1.5B/alpha_grpo/config_alpha0.yaml` |
| Linear schedule (`0` to `1`) | `Qwen2.5-3B/alpha_grpo/config_alpha01linear.yaml` | `Qwen2.5-1.5B/alpha_grpo/config_alpha01linear.yaml` | `Qwen2.5-Math-1.5B/alpha_grpo/config_alpha01linear.yaml` |
| Cosine schedule (`0` to `1`) | `Qwen2.5-3B/alpha_grpo/config_alpha01cosine.yaml` | `Qwen2.5-1.5B/alpha_grpo/config_alpha01cosine.yaml` | `Qwen2.5-Math-1.5B/alpha_grpo/config_alpha01cosine.yaml` |

## Launching a recipe

Pass the selected YAML file to the GRPO training entry point:

```shell
CONFIG=recipes/Qwen2.5-3B/alpha_grpo/config_alpha01linear.yaml

ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config "$CONFIG"
```

The default recipes use `hiyouga/math12k`, eight generations per prompt, colocated vLLM, and evaluation every 25 optimization steps. Output paths are relative to the repository and may be overridden with `--output_dir`.

## Algorithm fields

- `loss_type: dr_grpo` removes response-length normalization from the policy loss.
- `scale_rewards: false` selects the Dr. GRPO reward treatment.
- `reward_scale_alpha` specifies a constant Alpha-GRPO exponent.
- `reward_scale_alpha_start`, `reward_scale_alpha_end`, and `reward_scale_alpha_schedule` define a scheduled exponent.
- `num_generations_eval` allows evaluation to use a different group size from training.
