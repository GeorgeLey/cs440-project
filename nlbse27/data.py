"""Loading the dataset and the team's fixed validation split."""
import hashlib
import json

import numpy as np
from sklearn.model_selection import train_test_split

from .config import DATASET_ID, EXPECTED_FINGERPRINT, QUICK_N, SEED, VAL_FRACTION, VAL_INDICES


def load_raw():
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID)
    return add_labels(ds["train"].to_pandas()), add_labels(ds["test"].to_pandas())


def add_labels(df):
    labels = np.array(df["Label"].tolist())
    df = df.copy()
    df["y_vuln"], df["y_satd"] = labels[:, 0].astype(int), labels[:, 1].astype(int)
    df["joint"] = df["y_vuln"].astype(str) + df["y_satd"].astype(str)
    return df


def labels_of(df):
    return df[["y_vuln", "y_satd"]].to_numpy()


def make_split(train_full, path=VAL_INDICES):
    """Create the validation indices (10% of train, stratified on the label pair)."""
    _, idx = train_test_split(np.arange(len(train_full)), test_size=VAL_FRACTION,
                              stratify=train_full["joint"], random_state=SEED)
    idx = sorted(int(i) for i in idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(idx))
    return idx


def split_fingerprint(idx):
    return hashlib.md5(json.dumps(idx).encode()).hexdigest()[:10]


def quick(df, n=QUICK_N):
    if len(df) <= n:
        return df
    return train_test_split(df, train_size=n, stratify=df["joint"], random_state=SEED)[0].reset_index(drop=True)


def load_splits(quick_mode=False):
    """Return (train, val, test) dataframes. Test is the organizers' public test split."""
    train_full, test = load_raw()
    idx = json.loads(VAL_INDICES.read_text())
    fp = split_fingerprint(idx)
    if fp != EXPECTED_FINGERPRINT:
        raise RuntimeError(f"validation split fingerprint {fp} != {EXPECTED_FINGERPRINT}: results would not be comparable")
    mask = np.zeros(len(train_full), bool)
    mask[idx] = True
    train = train_full[~mask].reset_index(drop=True)
    val = train_full[mask].reset_index(drop=True)
    if quick_mode:
        train, val, test = quick(train), quick(val), quick(test)
    return train, val, test
