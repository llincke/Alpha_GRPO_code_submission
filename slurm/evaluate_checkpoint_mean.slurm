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

CHECKPOINT="${1:?Usage: sbatch slurm/evaluate_checkpoint_mean.slurm CHECKPOINT [WANDB_RUN] [WANDB_PROJECT] [OUTPUT_DIR] [REWARD_TRANSFORMS] [WANDB_ID] [WANDB_RESUME]}"
WANDB_RUN="${2:-$(basename "$CHECKPOINT")-mean-eval}"
WANDB_PROJECT="${3:-LLM-Finetuning_MATH_Qwen3B}"
OUTPUT_DIR="${4:-$CHECKPOINT/evaluation_mean_results}"
REWARD_TRANSFORMS="${5:-identity}"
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

RAW_MEAN_ARGS=()
if [ "${LOG_RAW_MEAN:-0}" = "1" ]; then
    RAW_MEAN_ARGS=(--log-raw-mean)
fi

openr1/bin/python scripts/eval/evaluate_checkpoint_mean.py \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-run "$WANDB_RUN" \
    "${WANDB_RESUME_ARGS[@]}" \
    --reward-transforms $REWARD_TRANSFORMS \
    "${RAW_MEAN_ARGS[@]}" \
    --temperature 0.6 \
    --top-p 0.95 \
    --max-new-tokens 4096 \
    --batch-size 16

# Examples:
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out arcsin
#   sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out "arcsin-normalized bernstein-normalized"
#   LOG_RAW_MEAN=1 sbatch slurm/evaluate_checkpoint_mean.slurm /path/to/checkpoint-1000 run-name project out bernstein-normalized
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
