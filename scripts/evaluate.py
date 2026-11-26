"""Official evaluation of a saved model on the public test split. Example: python scripts/evaluate.py --model models/tinycode_s42"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import load_splits
from nlbse27.evaluate import DEVICE, official_evaluate
from nlbse27.results import log_result

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True, help="model directory or Hugging Face id")
ap.add_argument("--split", choices=["val", "test"], default="test")
ap.add_argument("--repetitions", type=int, default=10)
ap.add_argument("--batch-size", type=int, default=600)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--no-log", action="store_true")
ap.add_argument("--notes", default="")
a = ap.parse_args()

_, val, test = load_splits(a.quick)
df = val if a.split == "val" else test
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(a.model, trust_remote_code=True)
res = official_evaluate(model, tok, df, repetitions=a.repetitions, batch_size=a.batch_size)
gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
for n in ("Vulnerability", "SATD"):
    print(f"{n:14s} P {res[n + '_precision']:.3f}  R {res[n + '_recall']:.3f}  F1 {res[n + '_f1']:.3f}")
print(f"mean F1 {res['mean_f1']:.4f} | runtime {res['runtime_s']:.2f}s ({gpu}) | GFLOPs {res['gflops']:,.1f} | score {res['score']:.4f}")
if not a.no_log:
    log_result(Path(a.model).name, res, split=a.split, quick=a.quick, notes=f"{a.notes} [{gpu}]".strip())
