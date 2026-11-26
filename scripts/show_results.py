"""Show all logged results.  --sort score (default: newest first)"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from nlbse27.results import load_results

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--sort", default="time")
ap.add_argument("--split", default=None)
a = ap.parse_args()
df = load_results()
if df.empty:
    sys.exit("No results logged yet.")
if a.split:
    df = df[df.split == a.split]
cols = [c for c in ("time", "who", "experiment", "split", "quick", "mean_f1", "Vulnerability_f1", "SATD_f1", "runtime_s",
                    "gflops", "score", "notes") if c in df]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 50)
print(df.sort_values(a.sort, ascending=a.sort == "time")[cols].to_string(index=False))
