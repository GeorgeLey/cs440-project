# cs440-project: NLBSE'27 multitask code classification

One small model reads a C/C++ function and predicts `[Vulnerability, SATD]`. Full write-up: [REPORT.md](REPORT.md).

Public test set: mean F1 **0.9154** (CodeBERT baseline 0.9102) at **7,341 GFLOPs** (baseline 2,666,510).
T4 runtime still has to be measured: run `notebooks/colab_t4_eval.ipynb` on a Colab T4.

## Set up

```bash
pip install torch            # pick the build for your machine
pip install -r requirements.txt
pip install -e .
python -m pytest tests       # 9 tests, fake data, no downloads
```

The dataset downloads from Hugging Face on first use. The validation split is the team's fixed file
`baselineCode/nlbse27_shared/val_indices.json` (fingerprint `810220dc77`, checked at load time).

## Use

```bash
python scripts/train.py --run smoke --quick --epochs 1      # check that it runs (minutes)
bash scripts/reproduce_final.sh                              # retrain the final model
python scripts/evaluate.py --model models/tinycode_final     # official procedure, public test split
python scripts/profile_model.py --model models/tinycode_final --full   # GFLOPs
python scripts/show_results.py --split val                   # everything logged
python scripts/plot_results.py                               # figures/f1_vs_cost.png
```

Trained models live in `models/` (git-ignored). The final model is `models/tinycode_final`; a copy is committed as `release/tinycode_final.zip` (unzip it into `models/`).
Load it with:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("models/tinycode_final", trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained("models/tinycode_final", trust_remote_code=True)
```

## Layout

| Path | What |
|---|---|
| `nlbse27/` | shared code: data, official evaluation, tokenizer, model, training, tuning, results log |
| `scripts/` | train, evaluate, profile, distillation teacher, small-encoder comparison, int8, plots |
| `baselineCode/` | the team's notebooks and the organizers' baseline notebook |
| `notebooks/colab_t4_eval.ipynb` | the T4 measurement |
| `results/` | one CSV per person |

Rules we keep: tune on validation, report on public test, change `data.py`, `evaluate.py` and `results.py` only by team agreement.
