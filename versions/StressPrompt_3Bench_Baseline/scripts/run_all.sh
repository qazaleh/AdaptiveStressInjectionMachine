#!/usr/bin/env bash
# Sequential, resumable execution of every model x benchmark. Re-running skips completed conditions.
# Raw stdout/stderr of each step goes to work/log_<step>.txt; milestones to work/run_all.log.
set -u
cd "$(dirname "$0")/.."
ROOT="$(cd ../.. && pwd)"
mkdir -p work
LOG=work/run_all.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() { local name=$1; shift; "$@" >> "work/log_${name}.txt" 2>&1; }

V1=(env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 "$ROOT/.venv/bin/python")

# ---- MMLU ------------------------------------------------------------------------------------------
say "MMLU smollm2 (batch 16)"
step mmlu_smollm2 "${V1[@]}" scripts/run_mmlu.py smollm2-1.7b-instruct full 16 || { say "FAILED mmlu smollm2"; exit 1; }
if [ ! -f work/mmlu_batch_qwen.txt ]; then
  say "MMLU qwen memory preflight at batch 48"
  if step mmlu_qwen_preflight "${V1[@]}" scripts/run_mmlu.py qwen2.5-3b-instruct preflight 48; then echo 48 > work/mmlu_batch_qwen.txt
  else
    say "preflight at 48 did not pass (>= 10.5 GB or error); trying fallback batch 16"
    step mmlu_qwen_preflight "${V1[@]}" scripts/run_mmlu.py qwen2.5-3b-instruct preflight 16 || { say "FAILED preflight 16"; exit 1; }
    echo 16 > work/mmlu_batch_qwen.txt
  fi
fi
QB=$(cat work/mmlu_batch_qwen.txt)
say "MMLU qwen (batch $QB)"
step mmlu_qwen "${V1[@]}" scripts/run_mmlu.py qwen2.5-3b-instruct full "$QB" || { say "FAILED mmlu qwen"; exit 1; }

# ---- BBH / IFEval --------------------------------------------------------------------------------------
source scripts/env.sh
for bench in bbh ifeval; do
  for m in smollm2-1.7b-instruct qwen2.5-3b-instruct; do
    say "$bench $m"
    step "${bench}_${m%%-*}" "$PY" scripts/run_harness.py "$m" "$bench" || { say "FAILED $bench $m"; exit 1; }
  done
done
say "ALL RUNS COMPLETE"
