"""The organizers' evaluation and scoring. Change only by team agreement.

`official_evaluate` mirrors CodeBERT_baseline.ipynb: tokenize the whole set at once
(padding=True, truncation=True, max_length=512), batches of 600, 10 repetitions per
batch under autocast, forward passes timed and FLOPs counted with torch.profiler.

What the profiler counts (torch/csrc/profiler/util.cpp): aten::mm, bmm, baddbmm, conv2d, add and mul.
It does NOT count conv1d, embeddings, or fused attention kernels (scaled_dot_product_attention).
Our models therefore use Conv2d (counted) instead of Conv1d, and `flops.py` gives an analytical
count for comparison, so that our numbers do not look good only because of what the counter misses.
"""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import LABEL_NAMES, MAX_AVG_GFLOPS, MAX_AVG_RUNTIME, MAX_LENGTH

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(preds, labels):
    """Precision / recall / F1 per label, same arithmetic as the organizers."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    out = {}
    for i, name in enumerate(LABEL_NAMES):
        p, y = preds[:, i], labels[:, i]
        tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = prec, rec, f1
    out["mean_f1"] = float(np.mean([out[f"{n}_f1"] for n in LABEL_NAMES]))
    return out


def competition_score(mean_f1, runtime_s, gflops):
    return (0.6 * mean_f1
            + 0.2 * max((MAX_AVG_RUNTIME - runtime_s) / MAX_AVG_RUNTIME, 0)
            + 0.2 * max((MAX_AVG_GFLOPS - gflops) / MAX_AVG_GFLOPS, 0))


def official_evaluate(model, tokenizer, df, thresholds=(0.5, 0.5), batch_size=600, repetitions=10,
                      max_length=MAX_LENGTH, device=DEVICE, text_fn=None, progress=True):
    """The organizers' evaluation. Returns metrics + runtime_s + gflops + score (totals over `df`)."""
    device = torch.device(device)
    model.to(device).eval()
    texts = df["Function"].tolist() if text_fn is None else [text_fn(t) for t in df["Function"]]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"]), batch_size=batch_size)
    total_time, total_gflops, preds = 0.0, 0.0, []
    thr = torch.tensor(thresholds, device=device)
    for n, (input_ids, attention_mask) in enumerate(loader):
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        begin = time.time()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            with torch.profiler.profile(with_flops=True) as prof:
                for _ in range(repetitions):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        total_time += time.time() - begin
        total_gflops += sum(k.flops for k in prof.key_averages()) / 1e9
        probs = torch.sigmoid(outputs.logits.float())
        preds.extend((probs > thr).int().cpu().numpy().tolist())
        if progress:
            print(f"\rofficial eval {min((n + 1) * batch_size, len(df))}/{len(df)}", end="", flush=True)
    if progress:
        print()
    res = compute_metrics(np.array(preds), np.array(df["Label"].tolist()))
    res["runtime_s"], res["gflops"] = total_time / repetitions, total_gflops / repetitions
    res["score"] = competition_score(res["mean_f1"], res["runtime_s"], res["gflops"])
    res["n_rows"], res["thresholds"], res["device"] = len(df), list(thresholds), str(device)
    res["preds"] = preds
    return res


@torch.no_grad()
def predict_probs(model, tokenizer, df, batch_size=256, max_length=MAX_LENGTH, device=DEVICE, text_fn=None):
    """Fast prediction without profiling. Use this for tuning on the validation split."""
    device = torch.device(device)
    model.to(device).eval()
    texts = df["Function"].tolist() if text_fn is None else [text_fn(t) for t in df["Function"]]
    out = np.zeros((len(texts), 2), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])  # similar lengths together -> less padding
    for i in range(0, len(texts), batch_size):
        idx = order[i:i + batch_size]
        enc = tokenizer([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return out
