#!/bin/bash
# Phase B driver: MMLU first (memory-critical), stop if any group exceeds 10.5 GB reserved.
cd "$(dirname "$0")/../.." && source scripts/env.sh
export HARNESS_VARIANT=override HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for g in mmlu_b4 gen_math gen_bbh; do
  $PY scripts/run_harness.py B $g > override/work/phaseB_$g.log 2>&1 || { echo "$g FAILED"; exit 1; }
  peak=$($PY -c "import json;print(json.load(open('override/work/run_phaseB_$g.json'))['peak_gpu_memory_reserved_gb'])")
  echo "$g done, peak $peak GB"
  $PY -c "import sys; sys.exit(0 if $peak < 10.5 else 1)" || { echo "STOP: $g peak $peak GB > 10.5"; exit 2; }
done
echo "phase B complete"
