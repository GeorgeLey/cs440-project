"""One CSV of results per person (results/<user>.csv), so there are no merge conflicts."""
from datetime import datetime

import pandas as pd

from .config import RESULTS_DIR, current_user


def log_result(experiment, res, split, quick=False, notes="", path=None):
    """Append one row. `res` is a dict of numbers; `split` is 'val' or 'test'."""
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "who": current_user(), "experiment": experiment,
           "split": split, "quick": quick}
    for k, v in res.items():
        if k == "preds":
            continue
        if isinstance(v, float):
            v = round(v, 4)
        row[k] = v
    row["notes"] = notes
    path = path or RESULTS_DIR / f"{current_user()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(path) if path.exists() else pd.DataFrame(), pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"logged '{experiment}' ({split}) -> {path}")


def load_results():
    files = sorted(RESULTS_DIR.glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
