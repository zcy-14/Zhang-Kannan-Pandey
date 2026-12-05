"""Shared configuration. Every script and notebook imports from here."""
from pathlib import Path

SEED = 0

# Paths are relative to the repo root, so nothing is machine-specific.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLITS_DIR = ROOT / "splits"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# Class granularities (strings, per the project conventions).
GRANULARITIES = ("7", "18", "31")
SPLIT_TYPES = ("random", "session")

# Published pcapML leaderboard balanced accuracy (%), for comparison.
LEADERBOARD_BA = {"7": 81.9, "18": 66.2, "31": 60.9}

# Columns every model must write to results/results.csv.
RESULTS_COLUMNS = (
    "model", "granularity", "split", "balanced_acc", "macro_f1", "seconds", "notes",
)

# Train/test fraction for the random split (the paper's 75/25).
TEST_SIZE = 0.25
