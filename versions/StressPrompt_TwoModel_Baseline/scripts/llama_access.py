"""Stage 3 entry: attempt to obtain meta-llama/Meta-Llama-3-8B-Instruct with existing authorized HF access.
Looks for a local copy, then tries to download config.json (gated repo) into this experiment's HF cache. Records the
outcome in work/llama_access.json. Never prints a token. Never substitutes another model."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402


def main():
    from huggingface_hub import get_token, hf_hub_download
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "repo": T.MODELS["llama-3-8b-instruct"]["hf_id"]}
    local = [str(p) for base in [Path.home() / ".cache/huggingface/hub", T.EXP / ".hf_home/hub"]
             for p in base.glob("models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/*")]
    rec["local_copies"] = local
    rec["hf_token_available"] = bool(get_token() or os.environ.get("HF_TOKEN"))
    try:
        p = hf_hub_download(rec["repo"], "config.json")
        rec["access"] = "granted"
        rec["config_path"] = p
    except Exception as e:  # noqa: BLE001
        rec["access"] = "denied"
        rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
    (T.WORK / "llama_access.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    sys.exit(0 if rec["access"] == "granted" or local else 2)


if __name__ == "__main__":
    main()
