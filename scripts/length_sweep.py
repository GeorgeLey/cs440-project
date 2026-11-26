"""F1 on VALIDATION when a trained TinyCode model reads at most L tokens (shorter = cheaper).

Example: python scripts/length_sweep.py --model models/cnn_d128_n4_td --lengths 512 384 256 128
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import labels_of, load_splits
from nlbse27.evaluate import DEVICE, compute_metrics
from nlbse27.results import log_result
from nlbse27.train import encode, predict_ids

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True)
ap.add_argument("--lengths", type=int, nargs="+", default=[512, 384, 256, 128, 64])
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
_, val, _ = load_splits(a.quick)
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(a.model, trust_remote_code=True).to(DEVICE)
for L in a.lengths:
    ids = encode(tok, val["Function"].tolist(), L)
    res = compute_metrics((predict_ids(model, ids, DEVICE) > 0.5).astype(int), labels_of(val))
    print(f"max_length {L}: val mean F1 {res['mean_f1']:.4f} (vuln {res['Vulnerability_f1']:.4f}, SATD {res['SATD_f1']:.4f})", flush=True)
    log_result(f"{Path(a.model).name}_L{L}", res, split="val", quick=a.quick, notes="same model, shorter input at inference")
