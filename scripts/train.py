"""Train a TinyCode model.  Example: python scripts/train.py --run tinycode_s42 --d-model 128 --n-layers 4 --epochs 8"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from nlbse27.data import load_splits
from nlbse27.results import log_result
from nlbse27.train import train_model

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True, help="name of the run; the model goes to models/<run>")
ap.add_argument("--d-model", type=int, default=128)
ap.add_argument("--n-layers", type=int, default=4)
ap.add_argument("--kernel-size", type=int, default=5)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--token-dropout", type=float, default=0.0)
ap.add_argument("--whitespace", action="store_true", help="keep leading-newline/blank-line tokens (dataset formatting artifact)")
ap.add_argument("--init", choices=["small", "torch"], default="torch")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--pos-weight", choices=["sqrt", "auto"], default=None, help="up-weight rare labels (default: off)")
ap.add_argument("--teacher", default=None, help=".npy with (n_train, 2) teacher probabilities (distillation)")
ap.add_argument("--soft-alpha", type=float, default=0.5)
ap.add_argument("--notes", default="")
ap.add_argument("--quick", action="store_true", help="tiny subsets, to check that things run")
a = ap.parse_args()

train, val, _ = load_splits(a.quick)
soft = np.load(a.teacher) if a.teacher else None
out, meta = train_model(a.run, train, val, d_model=a.d_model, n_layers=a.n_layers, kernel_size=a.kernel_size,
                        dropout=a.dropout, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size,
                        max_length=a.max_length, pos_weight=a.pos_weight, seed=a.seed, soft_labels=soft,
                        soft_alpha=a.soft_alpha, token_dropout=a.token_dropout, whitespace=a.whitespace, init=a.init, extra_meta={"notes": a.notes, "quick": a.quick})
log_result(a.run, {"mean_f1": meta["val_mean_f1_tuned"], "Vulnerability_f1": meta["val_vuln_f1_tuned"],
                   "SATD_f1": meta["val_satd_f1_tuned"], "mean_f1_at_0.5": meta["val_mean_f1_at_half"],
                   "parameters": meta["parameters"], "best_epoch": meta["best_epoch"]},
           split="val", quick=a.quick, notes=a.notes or "thresholds tuned on val (optimistic: same split)")
