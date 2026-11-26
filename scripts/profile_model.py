"""GFLOPs (as the organizers' profiler counts them) over the public test set, at several max_length values.

GFLOPs depend only on input shapes, so this works without a GPU: for CodeBERT at 512 it gives exactly the
2,666,510 that the organizers' T4 run reports. Runtime does depend on the hardware and is not measured here.
Example: python scripts/profile_model.py --model models/cnn_d128_n4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import load_splits
from nlbse27.results import log_result

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True)
ap.add_argument("--lengths", type=int, nargs="+", default=[512, 384, 256, 128])
ap.add_argument("--full", action="store_true", help="one pass over all of test (exact; needed for length-aware models)")
ap.add_argument("--no-log", action="store_true")
a = ap.parse_args()

_, _, test = load_splits()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(a.model, trust_remote_code=True).eval()
texts = test["Function"].tolist()
params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"{a.model}: {params:.2f}M parameters")
for L in a.lengths:
    enc = tok(texts, truncation=True, max_length=L, padding=True, return_tensors="pt")
    n = len(texts) if a.full else 8
    total = 0.0
    for i in range(0, n, 600):
        x, m = enc["input_ids"][i:min(i + 600, n)], enc["attention_mask"][i:min(i + 600, n)]
        with torch.no_grad(), torch.profiler.profile(with_flops=True) as p:
            model(input_ids=x, attention_mask=m)
        total += sum(k.flops for k in p.key_averages()) / 1e9
    total *= len(texts) / n
    cut = sum(len(s) > L for s in tok(texts, truncation=False)["input_ids"]) / len(texts)
    print(f"  max_length {L}: {total:,.0f} GFLOPs on public test | padded width {enc['input_ids'].shape[1]} | rows truncated {100 * cut:.2f}%", flush=True)
    if not a.no_log:
        log_result(f"profile_{Path(a.model).name}_L{L}", {"gflops": total, "parameters": params * 1e6, "truncated_share": cut},
                   split="test", notes="GFLOPs only (hardware independent); no accuracy measured")
