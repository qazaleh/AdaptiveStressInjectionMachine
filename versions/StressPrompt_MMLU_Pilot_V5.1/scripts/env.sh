# Source before running anything in this pilot folder. Harness venv reused read-only; caches local to this folder.
EXP=/home/qazaleh/Projects/DeeplearningCourse/FinalProject/AdaptiveStressInjectionMachine/versions/StressPrompt_MMLU_Pilot_V5.1
export HF_HOME=$EXP/.hf_home
export HF_DATASETS_CACHE=$EXP/.hf_home/datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PY=/home/qazaleh/Projects/DeeplearningCourse/FinalProject/AdaptiveStressInjectionMachine/versions/LM_Harness_Baseline_Validation/.venv/bin/python
