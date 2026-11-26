"""Fine-tune a small pretrained encoder (Person 2's "smaller encoder" direction) as a comparison point.

Example: python scripts/finetune_pretrained.py --model google/bert_uncased_L-2_H-128_A-2 --run bert_tiny --epochs 2
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.config import MODELS_DIR
from nlbse27.data import labels_of, load_splits
from nlbse27.evaluate import DEVICE, compute_metrics
from nlbse27.results import log_result
from nlbse27.train import bucketed_batches, encode, set_seed
from nlbse27.tuning import tune_thresholds

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

set_seed()
train, val, _ = load_splits(a.quick)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=2, problem_type="multi_label_classification").to(DEVICE)
pad = tok.pad_token_id
ids_tr, ids_va = encode(tok, train["Function"].tolist(), a.max_length), encode(tok, val["Function"].tolist(), a.max_length)
y_tr, y_va = torch.tensor(labels_of(train), dtype=torch.float32), labels_of(val)
lengths = np.array([len(s) for s in ids_tr])
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * len(bucketed_batches(lengths, a.batch_size, np.random.default_rng(0)))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.06)
rng, lossf, t0 = np.random.default_rng(42), torch.nn.BCEWithLogitsLoss(), time.time()
amp = DEVICE.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=amp)


def run(ids):  # pads with the tokenizer's pad id, which is not 0 for every model
    n = max(map(len, ids))
    x = torch.full((len(ids), n), pad)
    for j, s in enumerate(ids):
        x[j, :len(s)] = torch.tensor(s)
    x = x.to(DEVICE)
    with torch.autocast(device_type=DEVICE.type, enabled=amp):
        return model(input_ids=x, attention_mask=(x != pad).long()).logits.float()


def evaluate():
    model.eval()
    P, order = np.zeros((len(ids_va), 2)), np.argsort([len(s) for s in ids_va])
    with torch.no_grad():
        for i in range(0, len(order), 256):
            ix = order[i:i + 256]
            P[ix] = torch.sigmoid(run([ids_va[j] for j in ix])).cpu().numpy()
    return P


for ep in range(1, a.epochs + 1):
    model.train()
    tot = 0.0
    for b in bucketed_batches(lengths, a.batch_size, rng):
        loss = lossf(run([ids_tr[j] for j in b]), y_tr[b].to(DEVICE))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item() * len(b)
    P = evaluate()
    res = compute_metrics((P > 0.5).astype(int), y_va)
    print(f"epoch {ep}: loss {tot / len(train):.4f} val mean F1 {res['mean_f1']:.4f} "
          f"(vuln {res['Vulnerability_f1']:.4f}, SATD {res['SATD_f1']:.4f}) {time.time() - t0:.0f}s", flush=True)
thr = tune_thresholds(P, y_va)
res = compute_metrics((P > np.array(thr)).astype(int), y_va)
out = MODELS_DIR / a.run
model.cpu().save_pretrained(out); tok.save_pretrained(out)
log_result(a.run, {"mean_f1": res["mean_f1"], "Vulnerability_f1": res["Vulnerability_f1"], "SATD_f1": res["SATD_f1"],
                   "parameters": sum(p.numel() for p in model.parameters()), "thresholds": str(thr)},
           split="val", quick=a.quick, notes=f"{a.model} fine-tuned, max_length {a.max_length}, thresholds tuned on val")
