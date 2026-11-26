"""Average the probabilities of one or more trained models on the TRAIN part, for distillation.

Note: these are in-sample predictions, so they are closer to the labels than a held-out teacher's would be.
Example: python scripts/make_teacher.py --models models/cnn_d256_n4 --out models/teacher_train.npy
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import load_splits
from nlbse27.evaluate import DEVICE
from nlbse27.train import encode, predict_ids

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
train, _, _ = load_splits()
P = []
for m in a.models:
    tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(m, trust_remote_code=True).to(DEVICE)
    P.append(predict_ids(model, encode(tok, train["Function"].tolist()), DEVICE))
np.save(a.out, np.mean(P, 0))
print("saved", a.out)
