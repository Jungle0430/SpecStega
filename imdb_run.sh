#!/usr/bin/env bash
# Run five independent IMDb experiments and their aggregate evaluation.
# Overrides: VERSION=v2 RESULT_DIR=results/imdb MAIN_SCRIPT=main.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DATASET=imdb
VERSION=${VERSION:-v1}
SEEDS=${SEEDS:-"2025 4096 8192 16384 65537"}
RESULT_DIR=${RESULT_DIR:-results/$VERSION/imdb}
PYTHON=${PYTHON:-.venv312/bin/python}
MAIN_SCRIPT=${MAIN_SCRIPT:-main.py}
TARGET_MODEL=${TARGET_MODEL:-/home/logs/mos_models/Qwen__Qwen3-8B}
DRAFT_MODEL=${DRAFT_MODEL:-/home/logs/mos_models/Qwen__Qwen3-0.6B}
PPL_MODEL=${PPL_MODEL:-/home/logs/mos_models/meta-llama__Llama-3.1-8B-Instruct}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export IMDB_PARQUET=${IMDB_PARQUET:-"$PWD/offline_data/imdb_test.parquet"}
mkdir -p "$RESULT_DIR"

evaluate() {
    local input_dir=$1
    local log_file=$2
    "$PYTHON" utils/eval.py \
        --dataset_name "$DATASET" \
        --output_dir "$input_dir" \
        --draft_model "$DRAFT_MODEL" \
        --target_model "$TARGET_MODEL" \
        --ppl_model "$PPL_MODEL" 2>&1 | tee "$log_file"
}

for SEED in $SEEDS; do
    OUT="$RESULT_DIR/seed_$SEED"
    mkdir -p "$OUT"
    printf '\n===== %s seed=%s =====\n' "$DATASET" "$SEED"

    "$PYTHON" "$MAIN_SCRIPT" \
        --version "$VERSION" \
        --target_model "$TARGET_MODEL" \
        --draft_model "$DRAFT_MODEL" \
        --dataset_name "$DATASET" \
        --seed "$SEED" \
        --shuffle_seed "$SEED" \
        --output_dir "$OUT" 2>&1 | tee "$OUT/generation.txt"

    generated=("$OUT"/*gen_table_*.jsonl)
    if [[ ${#generated[@]} -ne 1 || ! -f ${generated[0]} ]]; then
        printf 'Expected exactly one generated JSONL file in %s\n' "$OUT" >&2
        exit 1
    fi
    mv "${generated[0]}" "$OUT/gen_table_${DATASET}_seed${SEED}.jsonl"
    evaluate "$OUT" "$OUT/eval.txt"
done

ALL_RUNS="$RESULT_DIR/all_runs"
mkdir -p "$ALL_RUNS"
rm -f "$ALL_RUNS"/*.jsonl
for FILE in "$RESULT_DIR"/seed_*/gen_table_*.jsonl; do
    ln -sf "$(realpath "$FILE")" "$ALL_RUNS/$(basename "$FILE")"
done
evaluate "$ALL_RUNS" "$RESULT_DIR/all_runs.txt"
