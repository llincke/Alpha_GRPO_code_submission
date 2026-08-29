# Slurm launchers

The scripts in this directory are cluster-specific launch examples inherited from and adapted from Open-R1. They are optional: the canonical reproduction commands are the portable `accelerate launch` commands in the repository root README.

Slurm partitions, module names, GPU resource syntax, filesystem paths, and environment activation commands differ between clusters. Review and adapt every `#SBATCH` directive before submitting a job.

For a single-node job, the command executed by a Slurm script should be equivalent to:

```shell
ACCELERATE_LOG_LEVEL=info accelerate launch \
  --config_file recipes/accelerate_configs/zero2.yaml \
  src/open_r1/grpo.py \
  --config recipes/Qwen2.5-3B/alpha_grpo/config_alpha0.25.yaml
```

After selecting the best checkpoint using the separate training-validation dataset, final evaluation can be launched with:

```shell
python scripts/eval/evaluate_checkpoints.py \
  --checkpoint outputs/qwen2.5-3b/alpha-grpo-0.25/checkpoint-STEP \
  --output-dir results/qwen2.5-3b/alpha-grpo-0.25
```

The equivalent Slurm launcher is `slurm/evaluate_checkpoint.slurm`.

The Slurm files are not needed when running directly with Accelerate and may be omitted from the supplementary archive if they were not used to obtain reported results.
