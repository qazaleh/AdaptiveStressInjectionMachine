# IFEval only: env.sh + the experiment-local dependencies (validated venv and home directory untouched).
#   deps/site       langdetect 1.0.9 (sdist sha256 cbc1fef8...), immutabledict 4.3.1 (wheel sha256 c9facdc0...),
#                   extracted directly from the PyPI files (no pip); six comes from the validated venv.
#   deps/nltk_data  NLTK punkt_tab (nltk 3.10.4 downloader; directory mode go-w as NLTK requires).
source "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/env.sh"
export PYTHONPATH="$EXP/deps/site${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$EXP/deps/nltk_data"
