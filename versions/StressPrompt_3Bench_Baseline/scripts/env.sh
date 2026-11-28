# lm-eval runs (BBH, IFEval): validated venv read-only, this experiment's own copy of the dataset cache,
# and the preflight's isolated IFEval dependencies (read-only via PYTHONPATH / NLTK_DATA).
EXP="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export EXP
export HF_HOME="$EXP/.hf_home"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
PRE="$EXP/../BBH_IFEval_Preflight"
export PYTHONPATH="$PRE/deps/site"
export NLTK_DATA="$PRE/deps/nltk_data"
export PY="$EXP/../LM_Harness_Baseline_Validation/.venv/bin/python"
