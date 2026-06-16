#!/bin/bash
#SBATCH --job-name=eval-3B-GRPO
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1,gpumem_per_gpu:40GB
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/%x-%j.out
#SBATCH --error=./logs/%x-%j.err
#SBATCH --export=NONE

set -e

module load devel/cuda/12.8

cd $HOME/open-r1
source openr1/bin/activate

START_TIME=$(date +%s)
echo "START TIME: $(date)"

MODEL_DIR="${1:-/gpfs/bwfor/work/ws/ma_llincke-Results_MATH_Qwen3B/Qwen2.5-3B-GRPO-alpha01linear-G8-0612}"
WANDB_RUN="${2:-GRPO-alpha01linear-G8-0612}"
WANDB_PROJECT="${3:-LLM-Finetuning_MATH_Qwen3B}"
OUTPUT_DIR="${4:-$MODEL_DIR/evaluation_results}"
WANDB_ID="${5:-9onz3t68}"
WANDB_RESUME="${6:-must}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "Error: MODEL_DIR '$MODEL_DIR' does not exist"
    exit 1
fi

# Set CUDA devices explicitly (same as training)
export CUDA_VISIBLE_DEVICES=0

# NCCL settings (good practice for GPU communication, even with 1 GPU)
export NCCL_ASYNC_ERROR_HANDLING=1

WANDB_RESUME_ARGS=()
if [ -n "$WANDB_ID" ]; then
    WANDB_RESUME_ARGS=(--wandb-id "$WANDB_ID" --wandb-resume "$WANDB_RESUME")
fi

openr1/bin/python scripts/eval/evaluate_checkpoints.py \
    --model-dir "$MODEL_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-run "$WANDB_RUN" \
    "${WANDB_RESUME_ARGS[@]}" \
    --selection-samples 2 \
    --temperature 0.6 \
    --top-p 0.95 \
    --selection-max-new-tokens 2048 \
    --final-max-new-tokens 4096 \
    --batch-size 16

# If one of the default Hugging Face dataset IDs differs from the dataset you want,
# append overrides like:
#   --dataset aime24=org/repo:test --dataset olympiad=org/repo:config:test

END_TIME=$(date +%s)
echo "END TIME: $(date)"
ELAPSED_SECONDS=$((END_TIME - START_TIME))
HOURS=$((ELAPSED_SECONDS / 3600))
MINUTES=$(( (ELAPSED_SECONDS % 3600) / 60 ))
SECONDS=$((ELAPSED_SECONDS % 60))
echo "TOTAL JOB TIME: ${HOURS}h ${MINUTES}m ${SECONDS}s (${ELAPSED_SECONDS} seconds)"