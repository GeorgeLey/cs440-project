"""Fine-tune TinyCode for both labels. Saves the best epoch (by validation mean F1) plus nlbse_meta.json."""
import json
import random
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR

from .config import MAX_LENGTH, MODELS_DIR, SEED
from .data import labels_of
from .evaluate import DEVICE, compute_metrics
from .modeling_tinycode import TinyCodeConfig, TinyCodeForSequenceClassification
from .tokenizer import train_tokenizer
from .tuning import compute_pos_weight, tune_thresholds


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(tokenizer, texts, max_length=MAX_LENGTH):
    """Token ids per text, truncated the same way the official evaluation truncates."""
    out = []
    for i in range(0, len(texts), 5000):
        out += tokenizer(texts[i:i + 5000], truncation=True, max_length=max_length)["input_ids"]
    return out


def make_batch(ids, idx, device):
    seqs = [ids[i] for i in idx]
    L = max(1, max(map(len, seqs)))
    x = np.zeros((len(seqs), L), dtype=np.int64)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = s
    return torch.from_numpy(x).to(device)


def bucketed_batches(lengths, batch_size, rng):
    """Shuffled batches of similar length: shuffle, sort within 50-batch chunks, shuffle the batches."""
    perm = rng.permutation(len(lengths))
    chunks = np.array_split(perm, max(1, len(perm) // (batch_size * 50)))
    batches = []
    for c in chunks:
        c = c[np.argsort(lengths[c], kind="stable")]
        batches += [c[i:i + batch_size] for i in range(0, len(c), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict_ids(model, ids, device, batch_size=512):
    model.eval()
    order = np.argsort([len(s) for s in ids])
    probs = np.zeros((len(ids), 2), dtype=np.float32)
    for i in range(0, len(ids), batch_size):
        idx = order[i:i + batch_size]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=make_batch(ids, idx, device)).logits
        probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


def train_model(run_name, train_df, val_df, tokenizer=None, d_model=128, n_layers=4, kernel_size=5, dropout=0.1,
                epochs=6, lr=1e-3, batch_size=128, weight_decay=0.01, pos_weight=None, soft_labels=None,
                soft_alpha=0.5, token_dropout=0.0, whitespace=False, init="torch", max_length=MAX_LENGTH, seed=SEED, device=DEVICE, extra_meta=None):
    """Train on train_df; pick the best epoch and the per-label thresholds on val_df only.

    token_dropout: share of input tokens replaced by [UNK] during training (regularisation).
    soft_labels: optional (n_train, 2) teacher probabilities. The loss is then
        (1 - soft_alpha) * BCE(true labels) + soft_alpha * BCE(teacher probabilities)
    """
    set_seed(seed)
    device = torch.device(device)
    if tokenizer is None:
        tokenizer = train_tokenizer(train_df["Function"].tolist(), whitespace=whitespace)
    ids_tr, ids_va = encode(tokenizer, train_df["Function"].tolist(), max_length), encode(tokenizer, val_df["Function"].tolist(), max_length)
    y_tr, y_va = torch.tensor(labels_of(train_df), dtype=torch.float32), labels_of(val_df)
    lengths = np.array([len(s) for s in ids_tr])
    config = TinyCodeConfig(vocab_size=len(tokenizer), d_model=d_model, n_layers=n_layers, kernel_size=kernel_size,
                            dropout=dropout, max_position_embeddings=max_length, init=init)
    model = TinyCodeForSequenceClassification(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    steps_per_epoch = len(bucketed_batches(lengths, batch_size, np.random.default_rng(0)))
    sched = OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch + 1, pct_start=0.06)
    pw = None if pos_weight is None else torch.tensor(compute_pos_weight(labels_of(train_df), pos_weight)
                                                      if isinstance(pos_weight, str) else pos_weight,
                                                      dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    soft = None if soft_labels is None else torch.tensor(soft_labels, dtype=torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    unk = tokenizer.unk_token_id
    out_dir = MODELS_DIR / run_name
    best, history, t0 = -1.0, [], time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for b in bucketed_batches(lengths, batch_size, rng):
            x, y = make_batch(ids_tr, b, device), y_tr[b].to(device)
            if token_dropout:  # hide random tokens so the model cannot memorise rare identifiers
                x = torch.where((torch.rand(x.shape, device=device) < token_dropout) & (x != 0),
                                torch.full_like(x, unk), x)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(input_ids=x).logits
            loss = loss_fn(logits.float(), y)
            if soft is not None:
                loss = (1 - soft_alpha) * loss + soft_alpha * torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), soft[b].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(b); seen += len(b)
        probs = predict_ids(model, ids_va, device)
        res = compute_metrics((probs > 0.5).astype(int), y_va)
        history.append({"epoch": epoch, "train_loss": total / seen, "seconds": round(time.time() - t0),
                        **{k: v for k, v in res.items()}})
        print(f"epoch {epoch}/{epochs}: loss {total / seen:.4f} | val mean F1 {res['mean_f1']:.4f} "
              f"(vuln {res['Vulnerability_f1']:.4f}, SATD {res['SATD_f1']:.4f}) | {time.time() - t0:.0f}s", flush=True)
        if res["mean_f1"] > best:
            best, best_epoch, best_probs = res["mean_f1"], epoch, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    thresholds = tune_thresholds(best_probs, y_va)
    tuned = compute_metrics((best_probs > np.array(thresholds)).astype(int), y_va)
    # Bake thresholds into the logits so the organizers' hard-coded 0.5 gives the tuned decision.
    model.logit_bias.copy_(torch.tensor([-np.log(t / (1 - t)) for t in thresholds], dtype=torch.float32))
    out_dir.mkdir(parents=True, exist_ok=True)
    TinyCodeConfig.register_for_auto_class()
    TinyCodeForSequenceClassification.register_for_auto_class("AutoModelForSequenceClassification")
    model.cpu().save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {"run_name": run_name, "best_epoch": best_epoch, "val_thresholds": list(thresholds),
            "thresholds_baked_into_logit_bias": True, "val_mean_f1_at_half": best,
            "val_mean_f1_tuned": tuned["mean_f1"], "val_vuln_f1_tuned": tuned["Vulnerability_f1"],
            "val_satd_f1_tuned": tuned["SATD_f1"], "seed": seed, "max_length": max_length,
            "epochs": epochs, "lr": lr, "batch_size": batch_size, "weight_decay": weight_decay,
            "pos_weight": pos_weight, "distilled": soft_labels is not None, "soft_alpha": soft_alpha,
            "vocab_size": len(tokenizer), "d_model": d_model, "n_layers": n_layers, "kernel_size": kernel_size,
            "dropout": dropout, "token_dropout": token_dropout, "whitespace_tokens": whitespace, "init": init, "train_rows": len(train_df), "torch": torch.__version__,
            "device": str(device), "parameters": sum(p.numel() for p in model.parameters()), "history": history}
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "nlbse_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"best epoch {best_epoch}: val mean F1 {best:.4f} at 0.5, {tuned['mean_f1']:.4f} with tuned thresholds "
          f"{thresholds} -> saved to {out_dir}")
    return out_dir, meta
