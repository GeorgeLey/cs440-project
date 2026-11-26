#!/bin/bash
# Retrains the final model from scratch (train split only, seed 42; thresholds and epochs chosen on validation).
# About 3-4 h on a 24-thread CPU, minutes on a GPU. GPU/CPU results differ slightly from the reported run.
set -e
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
# 1. Teacher: d=256 CNN
$P scripts/train.py --run cnn_d256_n4_torch --d-model 256 --n-layers 4 --epochs 6 --dropout 0.15 --init torch
# 2. Soft labels from the teacher on the training split
$P scripts/make_teacher.py --models models/cnn_d256_n4_torch --out models/teacher_d256_train.npy
# 3. Final student: d=128, 50% true labels + 50% teacher probabilities
$P scripts/train.py --run tinycode_final --d-model 128 --n-layers 4 --epochs 8 --teacher models/teacher_d256_train.npy --soft-alpha 0.5
# 4. Public test, official procedure (run once, for reporting only)
$P scripts/evaluate.py --model models/tinycode_final --split test
