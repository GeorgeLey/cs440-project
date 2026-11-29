"""Error analysis of a trained model on the public test split (the numbers quoted in the paper).

Computes, from the model's predictions at the official 0.5 threshold:
  * 95% bootstrap intervals for per-label and mean F1 (1,000 resamples of test rows, seed 42)
  * SATD recall split by whether the function contains a comment at all
  * F1 on test rows that do not also appear in train (whitespace ignored)
  * F1 by input length (our tokenizer) and by project
  * the comment keyword rule TODO|FIXME|HACK|XXX as an SATD detector, for comparison
Writes results/test_analysis_<model>.json. Takes about a minute on a CPU.
Example: python scripts/analyze_test.py --model models/tinycode_final
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.config import RESULTS_DIR, SEED
from nlbse27.data import labels_of, load_splits
from nlbse27.evaluate import compute_metrics, predict_probs

# Same definitions as baselineCode/explore_data.ipynb (Person 3)
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
SATD_WORDS = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b", re.IGNORECASE)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", required=True)
ap.add_argument("--resamples", type=int, default=1000)
a = ap.parse_args()

train, _, test = load_splits()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(a.model, trust_remote_code=True)
probs = predict_probs(model, tok, test)
pred, y = (probs > 0.5).astype(int), labels_of(test)
out = {"model": Path(a.model).name, "n_rows": len(test), "overall": compute_metrics(pred, y)}


def f1s(p, t):
    m = compute_metrics(p, t)
    return m["Vulnerability_f1"], m["SATD_f1"], m["mean_f1"]


rng = np.random.default_rng(SEED)
boot = np.array([f1s(pred[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(a.resamples))])
out["bootstrap_95"] = {k: [round(float(np.percentile(boot[:, j], 2.5)), 4), round(float(np.percentile(boot[:, j], 97.5)), 4)]
                       for j, k in enumerate(["Vulnerability_f1", "SATD_f1", "mean_f1"])}

has_comment = test["Function"].map(lambda f: bool(COMMENT_RE.search(f))).to_numpy()
pos = y[:, 1] == 1
out["satd_recall_by_comment"] = {
    name: {"positives": int((pos & m).sum()), "found": int((pos & m & (pred[:, 1] == 1)).sum()),
           "recall": round(float((pred[pos & m, 1] == 1).mean()), 4) if (pos & m).any() else None}
    for name, m in (("with_comment", has_comment), ("without_comment", ~has_comment))}

norm = lambda s: re.sub(r"\s+", "", s)
seen = set(train["Function"].map(norm))  # train + validation = the organizers' whole public train file
seen |= set(load_splits()[1]["Function"].map(norm))
dup = test["Function"].map(lambda f: norm(f) in seen).to_numpy()
out["duplicates_of_train"] = int(dup.sum())
out["without_duplicates"] = compute_metrics(pred[~dup], y[~dup])

lengths = np.array([len(s) for s in tok(test["Function"].tolist(), truncation=False)["input_ids"]])
out["length_tokens"] = {"mean": round(float(lengths.mean()), 1), "median": int(np.median(lengths)),
                        "over_512_share": round(float((lengths > 512).mean()), 4)}
out["by_length"] = {}
for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 512), (512, 10**9)):
    m = (lengths >= lo) & (lengths < hi)
    if m.sum():
        r = compute_metrics(pred[m], y[m])
        out["by_length"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
            "rows": int(m.sum()), "vuln_rate": round(float(y[m, 0].mean()), 3),
            "Vulnerability_f1": round(r["Vulnerability_f1"], 4), "SATD_f1": round(r["SATD_f1"], 4)}

out["by_project"] = {}
for proj, idx in test.groupby("Projectname").indices.items():
    if len(idx) >= 500:
        r = compute_metrics(pred[idx], y[idx])
        out["by_project"][proj] = {"rows": len(idx), "vuln_rate": round(float(y[idx, 0].mean()), 3),
                                   "Vulnerability_f1": round(r["Vulnerability_f1"], 4)}

rule = test["Function"].map(lambda f: bool(SATD_WORDS.search(" ".join(COMMENT_RE.findall(f))))).to_numpy().astype(int)
for name, satd in (("keyword_rule", rule), ("model_or_rule", pred[:, 1] | rule)):
    r = compute_metrics(np.stack([pred[:, 0], satd], 1), y)
    out[name] = {"SATD_precision": round(r["SATD_precision"], 4), "SATD_recall": round(r["SATD_recall"], 4),
                 "SATD_f1": round(r["SATD_f1"], 4), "mean_f1_with_model_vuln": round(r["mean_f1"], 4)}

path = RESULTS_DIR / f"test_analysis_{out['model']}.json"
path.write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "by_project"}, indent=2))
print("by project:", json.dumps(out["by_project"]))
print("wrote", path)
