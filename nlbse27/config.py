"""Team settings. Keep these the same for everyone (copied from nlbse27_team_setup.ipynb)."""
import getpass
import os
import subprocess
from pathlib import Path

SEED = 42
DATASET_ID = "NLBSE/nlbse27-code-comment-classification"
BASELINE_ID = "NLBSE/nlbse27-code-comment-classification-baseline"
BASE_MODEL = "microsoft/codebert-base"
LABEL_NAMES = ["Vulnerability", "SATD"]  # column order inside `Label`
VAL_FRACTION = 0.10
MAX_LENGTH = 512  # same as the organizers' evaluation
QUICK_N = 2000  # rows per split with --quick

ROOT = Path(__file__).resolve().parent.parent
VAL_INDICES = ROOT / "baselineCode" / "nlbse27_shared" / "val_indices.json"
EXPECTED_FINGERPRINT = "810220dc77"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

MAX_AVG_RUNTIME = 1000  # seconds
MAX_AVG_GFLOPS = 3_000_000  # GFLOPs


def current_user():
    """Whose results these are: $NLBSE_USER, else git config user.name, else the login name."""
    if os.environ.get("NLBSE_USER"):
        return os.environ["NLBSE_USER"]
    try:
        out = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, cwd=ROOT)
        if out.stdout.strip():
            return out.stdout.strip().replace(" ", "_")
    except OSError:
        pass
    return getpass.getuser()
