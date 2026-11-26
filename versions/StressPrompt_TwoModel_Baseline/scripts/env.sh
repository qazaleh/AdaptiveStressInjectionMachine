# Source before running anything here. Reuses the validated Harness venv (read-only); all caches are local to this dir.
EXP=/home/qazaleh/Projects/DeeplearningCourse/FinalProject/AdaptiveStressInjectionMachine/versions/StressPrompt_TwoModel_Baseline
export HF_HOME=$EXP/.hf_home
export HF_DATASETS_CACHE=$EXP/.hf_home/datasets
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PY=/home/qazaleh/Projects/DeeplearningCourse/FinalProject/AdaptiveStressInjectionMachine/versions/StressPrompt_TwoModel_Baseline/../LM_Harness_Baseline_Validation/.venv/bin/python
