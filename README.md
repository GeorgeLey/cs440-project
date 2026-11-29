# TinyCode: NLBSE'27 multitask code classification (CS440 Group 16)

**Team:** George Ley, Ethan Obiri-Yeboah, Austin Reynolds (Colorado State University)
**GitHub repository:** https://github.com/GeorgeLey/cs440-project
**Report:** [`paper/main.pdf`](paper/main.pdf) (IEEE conference format, the format of the NLBSE'27 / ICSE'27 venue)

One small model reads a C/C++ function and predicts two labels, `[Vulnerability, SATD]`, for the
[NLBSE'27 tool competition](https://nlbse2027.github.io/tools/). TinyCode is a 2.7M-parameter gated, dilated
convolutional network trained from scratch on the competition data only.

| Public test set (30,655 functions) | Vuln. F1 | SATD F1 | Mean F1 | GFLOPs | Runtime | Score |
|---|---|---|---|---|---|---|
| CodeBERT baseline (organizers) | **0.939** | 0.881 | 0.910 | 2,666,510 | 192.1 s (T4) | 0.730 |
| **TinyCode (ours)** | 0.911 | **0.920** | **0.915** | **7,341** | 13.3 s (CPU)\* | **0.946**\* |

\*Runtime was measured on a CPU (Intel i7-13700K); the organizers measure on an NVIDIA T4, which we did not have.
F1 and GFLOPs do not depend on the hardware.

---

## 1. Requirements

- Python 3.10 or newer (we used 3.13.5), about 3 GB of disk for PyTorch and the dataset.
- **No GPU needed.** Everything below runs on a CPU. A CUDA GPU is used automatically if present.
- Internet access on first use: the dataset (about 130 MB) is downloaded from
  [Hugging Face](https://huggingface.co/datasets/NLBSE/nlbse27-code-comment-classification) and cached.
- Python packages: [`requirements.txt`](requirements.txt), pinned to the versions that produced every reported number.

## 2. Install

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On the CSU lab machines, run `unset PYTHONPATH` first: the lab's default `PYTHONPATH` makes the venv pick up
the system's packages instead of these.

## 3. Check that it works (about 2 minutes)

```bash
python -m pytest tests                                   # 9 tests, small fake data, no downloads, ~10 s
unzip release/tinycode_final.zip -d models/              # the trained model -> models/tinycode_final
python scripts/evaluate.py --model models/tinycode_final --no-log
```

The last command runs the organizers' evaluation procedure on the public test split. Expected output:

```
Vulnerability  P 0.915  R 0.907  F1 0.911
SATD           P 0.984  R 0.863  F1 0.920
mean F1 0.9154 | runtime ~13s (CPU) | GFLOPs 7,340.7 | score ~0.946
```

F1 and GFLOPs should match exactly; runtime depends on your machine.

## 4. Reproduce the numbers in the report

| Report item | Command | Time (CPU) |
|---|---|---|
| Table II (test results), score | `python scripts/evaluate.py --model models/tinycode_final` | 1 min |
| Bootstrap intervals, Table IV, SATD/comment breakdown, keyword rule, duplicates | `python scripts/analyze_test.py --model models/tinycode_final` | 2 min |
| GFLOPs and truncation at several input lengths | `python scripts/profile_model.py --model models/tinycode_final --full` | 2 min |
| Table III (all validation runs) | `python scripts/show_results.py --split val` (reads `results/ethanoy.csv`) | instant |
| Figure 2 | `python scripts/plot_results.py` | instant |
| Retrain the final model from scratch | `bash scripts/reproduce_final.sh` | 3-4 h (minutes on a GPU) |

`reproduce_final.sh` trains the d=256 teacher, computes its soft labels, trains the d=128 student
(seed 42) and evaluates it once on the public test split. It writes to `models/tinycode_final`, replacing the
unzipped copy (the original stays in `release/`). A GPU retrain gives close but not bit-identical results.

To train a single configuration, for example as a quick smoke test:

```bash
python scripts/train.py --run smoke --quick --epochs 1    # 2,000-row subsets, a few minutes
python scripts/train.py --help                            # all options (width, depth, distillation, ...)
```

Other scripts: `finetune_pretrained.py` (BERT-tiny comparison), `quantize_int8.py` (int8 check),
`length_sweep.py` (shorter inputs), `make_teacher.py` (distillation targets).

## 5. Use the model in your own code

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("models/tinycode_final", trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained("models/tinycode_final", trust_remote_code=True)
probs = model(**tok(["int f(char *p) { strcpy(buf, p); } // TODO fix"], return_tensors="pt")).logits.sigmoid()
# probs[:, 0] = vulnerability, probs[:, 1] = SATD; predict 1 when > 0.5 (tuned thresholds are built in)
```

## 6. Build the report

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`IEEEtran.cls` and `IEEEtran.bst` are included, so only a standard TeX Live install is needed.

## 7. Repository layout

| Path | Contents |
|---|---|
| `nlbse27/` | Python package: data loading and the fixed validation split, the organizers' evaluation and score, tokenizer, model, training, threshold tuning, results log |
| `scripts/` | command-line entry points listed above |
| `release/tinycode_final.zip` | the trained final model (weights, tokenizer, config, model code) |
| `results/` | every logged experiment (`ethanoy.csv`) and the test-set analysis (`test_analysis_tinycode_final.json`) |
| `figures/` | accuracy-vs-compute plot (PNG for slides, PDF for the paper) |
| `paper/` | report source (LaTeX) and `main.pdf` |
| `tests/` | unit tests (metrics, score formula, padding invariance, FLOP counting, training loop) |
| `baselineCode/` | the organizers' CodeBERT baseline notebook, the team setup notebook, the data exploration notebook, and the fixed validation split (`nlbse27_shared/val_indices.json`) |
| `notebooks/colab_t4_eval.ipynb` | measures runtime on a Colab T4 (not yet run) |
| `REPORT.md` | earlier internal engineering notes (superseded by the paper) |

Rules we kept: everything is tuned on the validation split (10% of train, fingerprint `810220dc77`, checked at
load time); the public test split is used only for reporting; no external data or pre-trained weights are used
in TinyCode.
