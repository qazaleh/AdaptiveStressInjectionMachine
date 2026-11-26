# Source before running anything in this experiment. Keeps every cache inside this directory.
EXP=/home/qazaleh/Projects/DeeplearningCourse/FinalProject/AdaptiveStressInjectionMachine/versions/LM_Harness_Baseline_Validation
export UV_CACHE_DIR=$EXP/.uv_cache
export HF_HOME=$EXP/.hf_home                 # benchmark datasets are downloaded here, not into ~/.cache
export HF_DATASETS_CACHE=$EXP/.hf_home/datasets
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export MODEL_PATH=/home/qazaleh/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1                        # frozen local Qwen2.5-3B-Instruct snapshot (read-only)
export PY=$EXP/.venv/bin/python
