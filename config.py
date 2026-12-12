"""All FlipSat settings. Results-relevant values are also fixed in PREREGISTRATION.md."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FLIPSAT_DATA", ROOT / "data"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

ARRAYS_FILE = DATA_DIR / "eurosat_rgb_uint8.npz"
SPLIT_FILE = RESULTS_DIR / "split.json"
NORM_FILE = RESULTS_DIR / "norm.json"
CHECKPOINT = RESULTS_DIR / "baseline_fp32.pt"

SEED = 42
SPLIT = (0.70, 0.15, 0.15)

BATCH_SIZE = 128
EPOCHS = 20
LR = 2e-3
WEIGHT_DECAY = 1e-4

FORMATS = ["fp32", "fp16", "int8"]
BITS = {"fp32": 32, "fp16": 16, "int8": 8}

K_GRID = [1, 2, 5, 10, 20, 50, 100, 200]
BER_GRID = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
N_TRIALS = 50
N_TRIALS_BITPOS = 30

CRITICAL_ACC = 0.50
EVAL_BATCH = 1024
BOOTSTRAP = 2000

KEEP_CLASSES = ["Highway", "Industrial", "Residential", "River", "SeaLake"]
