# V1 — FROZEN (2026-11-21)

V1 = everything at the project root as of the full run of 2026-11-20 (code `asim/`, `run.py`, `configs/`,
`prompts/prompt_bank.yaml`, `research/`, `tests/`, `data/`, `results/` incl. `results/cache/*.sqlite`).

- V1 files are left **in place** (no paths changed, nothing moved or deleted) and set read-only (`chmod -R a-w`).
  To re-run V1 analysis you must not need write access; V2 code writes only under `versions/V2/`.
- `project_core.sha256`: SHA-256 of all 106 V1 files (excl. `.venv`, `__pycache__`, `.pytest_cache`).
  Check any time: `sha256sum -c --quiet versions/V1/project_core.sha256` (run from project root).
- Off-disk verified backup: `/media/qazaleh/Data/ASIM_backups/V1_frozen_20261121/` (see `BACKUP_README.txt` there),
  incl. `.venv`, exact HF model/dataset revisions, session logs. Mount with `udisksctl mount -b /dev/sda`.
- Cached inference: qwen2.5-3b 282,312 calls; smollm2-1.7b 285,221 calls (SQLite `results` table,
  key = sha256(model signature, kind, params, rendered prompt)). Any V2 prompt that renders byte-identically to a
  V1 prompt hits this cache; open it read-only (`?mode=ro`) from V2.
- V1 prompt bank status: experimenter-written, **not** human-rated; nominal levels only.

New work: `versions/V2/`.
