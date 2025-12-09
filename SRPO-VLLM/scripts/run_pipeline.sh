#!/bin/bash

# =========================================================
# Self-Refining DPO Pipeline Orchestrator
# =========================================================

set -e # Exit immediately on error

# 1. Setup Environment
PROJECT_ROOT=$(pwd)
export PYTHONPATH="${PROJECT_ROOT}:$PYTHONPATH"

# 2. Config
ITERATIONS=3
OUTPUT_DIR="${PROJECT_ROOT}/output"
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# Initial Models
BASE_MODEL="mistralai/Mistral-7B-Instruct-v0.2"
CURRENT_POLICY="$BASE_MODEL"
REF_MODEL="$BASE_MODEL" # Reference model stays frozen

echo ">>> Starting Pipeline. Output: $OUTPUT_DIR"

# 3. Iteration Loop
for (( i=1; i<=ITERATIONS; i++ ))
do
    echo ""
    echo "##################################################"
    echo " ITERATION $i / $ITERATIONS"
    echo " Policy: $CURRENT_POLICY"
    echo "##################################################"

    # --- Step A: Generation (vLLM) ---
    echo "[Bash] Starting Data Generation..."
    python step_generate.py \
        --model_name_or_path "$CURRENT_POLICY" \
        --dataset_name "openbmb/UltraFeedback" \
        --output_dir "$OUTPUT_DIR" \
        --iter_id "$i" \
        --num_prompts 1000 \
        --tensor_parallel_size 1 \
        --delta_threshold 1.0 \
        > "$LOG_DIR/gen_iter_$i.log" 2>&1

    DATA_FILE="$OUTPUT_DIR/data_iter_$i.jsonl"

    # Check for empty data
    if [ ! -s "$DATA_FILE" ]; then
        echo "Error: Data generation failed or produced 0 samples."
        exit 1
    fi
    NUM_SAMPLES=$(wc -l < "$DATA_FILE")
    echo "[Bash] Generated $NUM_SAMPLES preference pairs."

    # --- Step B: Training (DPO) ---
    echo "[Bash] Starting DPO Training..."
    python step_train.py \
        --model_name_or_path "$CURRENT_POLICY" \
        --ref_model_name_or_path "$REF_MODEL" \
        --output_dir "$OUTPUT_DIR" \
        --iter_id "$i" \
        --learning_rate 5e-7 \
        --batch_size 1 \
        --gradient_accumulation_steps 16 \
        --gradient_checkpointing True \
        > "$LOG_DIR/train_iter_$i.log" 2>&1

    # --- Step C: Update Policy Pointer ---
    NEW_POLICY="$OUTPUT_DIR/policy_iter_$i"

    if [ -d "$NEW_POLICY" ]; then
        CURRENT_POLICY="$NEW_POLICY"
        echo "[Bash] Policy updated to: $CURRENT_POLICY"
    else
        echo "Error: Training output directory missing."
        exit 1
    fi

done

echo ">>> Pipeline Finished."