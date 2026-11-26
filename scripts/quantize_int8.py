"""Dynamic int8 quantization of the Linear layers, on VALIDATION, CPU only.

PyTorch dynamic quantization has no CUDA kernels, and quantized operators are invisible to the organizers'
FLOP counter. So int8 cannot honestly improve the competition score; this measures what it does on a CPU.
Example: python scripts/quantize_int8.py --model models/bert_tiny
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import labels_of, load_splits
from nlbse27.evaluate import compute_metrics, predict_probs
from nlbse27.results import log_result

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True)
ap.add_argument("--rows", type=int, default=4000)
a = ap.parse_args()
_, val, _ = load_splits()
val = val.sample(a.rows, random_state=42).reset_index(drop=True)
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(a.model, trust_remote_code=True).eval()
q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
for name, m in (("fp32", model), ("int8", q)):
    with tempfile.TemporaryDirectory() as d:
        torch.save(m.state_dict(), f"{d}/w.pt")
        size = os.path.getsize(f"{d}/w.pt") / 1e6
    t = time.time()
    P = predict_probs(m, tok, val, device="cpu")
    sec = time.time() - t
    res = compute_metrics((P > 0.5).astype(int), labels_of(val))
    print(f"{name}: mean F1 {res['mean_f1']:.4f} | {sec:.1f}s CPU | {size:.1f} MB")
    log_result(f"{Path(a.model).name}_{name}", {**res, "cpu_seconds": sec, "size_mb": size, "n_rows": len(val)},
               split="val", notes=f"dynamic int8 check on {len(val)} val rows, CPU, threshold 0.5")
