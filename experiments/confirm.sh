#!/bin/sh
# Run from the workspace root. The discovery seed (2023) fixed these choices.
set -eu
PYTHON=${PYTHON:-python3}
seed=${1:?Usage: sh experiments/confirm.sh SEED}
for dataset in Weather ETTh1; do
    for model in MixLinear DLinear; do
        out="results/confirm_${dataset}_${model}_96_s${seed}"
        if [ ! -f "$out/summary.json" ]; then
            "$PYTHON" experiments/run.py --protocol comparison --dataset "$dataset" --model "$model" \
                --horizon 96 --seed "$seed" --alpha .25 --train-fraction 1 --out "$out"
        fi
    done
    "$PYTHON" experiments/diagnose.py "results/confirm_${dataset}_MixLinear_96_s${seed}" \
        "results/confirm_${dataset}_DLinear_96_s${seed}" --family quarter_channel \
        --out "results/diagnostics/${dataset}_locked_s${seed}.json"
done
