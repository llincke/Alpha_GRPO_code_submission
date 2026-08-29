#!/bin/bash
#SBATCH --job-name=eval-mean
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1,gpumem_per_gpu:40GB
#SBATCH --mem=80G
#SBATCH --time=4:00:00
#SBATCH --output=./logs/%x-%j.out
#SBATCH --error=./logs/%x-%j.err
#SBATCH --export=NONE

set -e

module load devel/cuda/12.8

cd $HOME/open-r1
source openr1/bin/activate

START_TIME=$(date +%s)
echo "START TIME: $(date)"

CHECKPOINT="${1:?Usage: sbatch slurm/evaluate_checkpoint_mean.slurm CHECKPOINT [WANDB_RUN] [WANDB_PROJECT] [OUTPUT_DIR] [MEAN_METRICS] [WANDB_ID] [WANDB_RESUME]}"
WANDB_RUN="${2:-$(basename "$CHECKPOINT")-mean-eval}"
WANDB_PROJECT="${3:-LLM-Finetuning_MATH_Qwen3B}"
OUTPUT_DIR="${4:-$CHECKPOINT/evaluation_results_2}"
MEAN_METRICS="${5:-raw}"
WANDB_ID="${6:-}"
WANDB_RESUME="${7:-allow}"

if [ ! -d "$CHECKPOINT" ]; then
    echo "Error: CHECKPOINT '$CHECKPOINT' does not exist"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=0
export NCCL_ASYNC_ERROR_HANDLING=1

WANDB_RESUME_ARGS=()
if [ -n "$WANDB_ID" ]; then
    WANDB_RESUME_ARGS=(--wandb-id "$WANDB_ID" --wandb-resume "$WANDB_RESUME")
fi

openr1/bin/python scripts/eval/evaluate_checkpoints.py \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-run "$WANDB_RUN" \
    "${WANDB_RESUME_ARGS[@]}" \
    --mean-metrics $MEAN_METRICS \
    --temperature 0.6 \
    --top-p 0.95 \
    --max-new-tokens 4096 \
    --batch-size 16

#    --no-pass-at-k \

# Examples:
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out grpo
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out "grpo grpo_G"
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out "raw alpha0 alpha0_G"
#
# If one of the default Hugging Face dataset IDs differs from the dataset you want,
# append overrides in the Python command like:
#   --dataset aime24=org/repo:test --dataset olympiad=org/repo:config:test

END_TIME=$(date +%s)
echo "END TIME: $(date)"
ELAPSED_SECONDS=$((END_TIME - START_TIME))
HOURS=$((ELAPSED_SECONDS / 3600))
MINUTES=$(( (ELAPSED_SECONDS % 3600) / 60 ))
SECONDS=$((ELAPSED_SECONDS % 60))
echo "TOTAL JOB TIME: ${HOURS}h ${MINUTES}m ${SECONDS}s (${ELAPSED_SECONDS} seconds)"
