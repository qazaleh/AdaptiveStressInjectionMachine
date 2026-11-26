# Source before running any script here. Uses the validated lm-eval 0.4.13 venv read-only.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export EXP
export HF_HOME="$EXP/.hf_home"            # BBH / IFEval datasets go here, never into other experiments' caches
export PYTHONDONTWRITEBYTECODE=1          # no __pycache__ inside the validated venv
export TOKENIZERS_PARALLELISM=false
export PY="$EXP/../LM_Harness_Baseline_Validation/.venv/bin/python"
