"""Paths, seeds and constants for the V3 prompt-dataset pipeline (CPU only; never loads model weights)."""
from pathlib import Path

V3 = Path(__file__).resolve().parent.parent
ROOT = V3.parent.parent                                   # project root (V1 frozen there, read-only)
DATA = Path("/media/qazaleh/Data/ASIM_V3_data")           # large files (raw downloads, intermediates)
RAW = DATA / "raw"
WORK = DATA / "work"

SEED = 20261122
SPLIT_FRACS = {"train": 0.70, "validation": 0.15, "test": 0.15}
FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
FRAMEWORK_NAMES = {"SCT": "Stress and Coping Theory", "JDC": "Job Demand-Control Model",
                   "COR": "Conservation of Resources Theory", "ERI": "Effort-Reward Imbalance Model"}
LEVELS = list(range(1, 11))
FAMILIES = ["A", "B"]
PAIRS_PER_CELL_CAP = 160          # scenario-framework pairs per framework x level cell (x2 families => prompts)
LENGTH_TOLERANCE = 0.10           # control token length within +/-10% of the pressure prompt
NEAR_DUP_SOURCE = 0.80            # TF-IDF cosine for near-duplicate SOURCE clusters
NEAR_DUP_PROMPT = 0.90            # TF-IDF cosine for near-duplicate PROMPTS (same family)

TOKENIZERS = {"qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
              "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}

LICENSES = {"SAD": "MIT (PervasiveWellbeingTech/Stress-Annotated-Dataset-SAD)",
            "DREADDIT": "Research distribution by the authors (Turcan & McKeown 2019); no license file; Reddit-derived "
                        "text - research use only, source text not redistributed",
            "ED": "CC BY-NC 4.0 (facebookresearch/EmpatheticDialogues) - non-commercial; derivatives must attribute",
            "EMOWORK": "CC BY-NC-ND 4.0, restricted access (Zenodo 17513978) - NOT ACCESSED"}
