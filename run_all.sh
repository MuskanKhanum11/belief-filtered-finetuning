#!/usr/bin/env bash
# Runs the whole experiment.   bash run_all.sh configs/smoke.json
# Add RUN_DISTILL=1 in front to also distil the belief model (step 1):
#   RUN_DISTILL=1 bash run_all.sh configs/full.json
set -euo pipefail
CONFIG="${1:-configs/smoke.json}"

echo "== Step 0: data ==";             python src/00_make_data.py --config "$CONFIG"
ADAPTER_ARG=""
if [ "${RUN_DISTILL:-0}" = "1" ]; then
  echo "== Step 1: distil belief model =="
  python src/01_distill_belief.py --config "$CONFIG" --output outputs/belief_student
  ADAPTER_ARG="--adapter outputs/belief_student"
fi
echo "== Step 2: belief filter ==";    python src/02_filter_data.py --config "$CONFIG" $ADAPTER_ARG
echo "== Step 3a: fine-tune on ALL candidates (baseline) =="
python src/03_finetune_lora.py --config "$CONFIG" --data data/train_candidates.jsonl --output outputs/unfiltered
echo "== Step 3b: fine-tune on FILTERED data =="
python src/03_finetune_lora.py --config "$CONFIG" --data data/train_filtered.jsonl --output outputs/filtered
echo "== Step 4: evaluate =="
python src/04_evaluate.py --config "$CONFIG" --name base
python src/04_evaluate.py --config "$CONFIG" --name unfiltered --adapter outputs/unfiltered
python src/04_evaluate.py --config "$CONFIG" --name filtered   --adapter outputs/filtered
echo "== Step 5: summary ==";          python src/05_summarise.py
