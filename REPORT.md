# Person 2 report: an efficient model for NLBSE'27 code classification

Date: 25 November 2026. Submission deadline: 27 November 2026 (Anywhere on Earth).

## 1. The short version

- We have a trained model (`models/tinycode_final`): a 2.7M-parameter convolutional network, trained from scratch on the competition's training functions only.
- On the **public test set** its mean F1 is **0.9154** (CodeBERT baseline 0.9102), using **7,341 GFLOPs** instead of 2,666,510. That is 363 times less.
- The competition score would be about **0.946** if T4 runtime is close to the 13 s measured on our CPU. The baseline scores 0.7299. **T4 runtime is not measured yet**: no GPU was reachable, so someone must run the Colab notebook (about 10 minutes).
- The gain is nearly all from being cheap. Our mean F1 is **not statistically better** than the baseline's (95% interval 0.906 to 0.925 contains 0.910).
- **Vulnerability F1 is worse than the baseline: 0.911 against 0.939**, and that difference is real. SATD F1 is better: 0.920 against 0.881. The team's rule "vulnerability F1 must not drop" is therefore **not met**.

## 2. Where the repo stood (and what it did not contain)

The prompt described a package (`nlbse27/`), scripts, tests, results and branches. **None of them existed in this repo.** It had two commits and three notebooks (organizers' baseline, team setup, data exploration), plus the validation split. Nobody had logged results. I built the package from the notebooks' code, so the evaluation function is a port of the organizers' cell.
There is no Person 1 or Person 3 code or result in the repo beyond the data-exploration notebook, so there is nothing to combine yet.

## 3. Why small models win the score

score = 0.6 × mean F1 + 0.2 × (1 − runtime/1000) + 0.2 × (1 − GFLOPs/3,000,000), with each term never below 0.

| Component | CodeBERT, public test (30,655 rows) | CodeBERT, hidden set (2× rows) |
|---|---|---|
| 0.6 × mean F1 (0.910) | 0.546 | 0.546 |
| runtime (192 s / ~384 s on a T4) | 0.162 | 0.123 |
| GFLOPs (2.67M / 5.33M) | 0.022 | **0.000** |
| **total** | **0.730** | **0.669** |

On the hidden set CodeBERT loses the whole GFLOP term. Also, 0.01 of mean F1 is worth 0.006, the same as 30 s of runtime or 90,000 GFLOPs.
So a tiny model can give up a little F1 and still be far ahead, and a small model also beats a big one that is only slightly more accurate.

I checked that our counter matches the organizers': profiling CodeBERT on this CPU gives 2,666,510 GFLOPs, exactly their T4 number. GFLOPs do not depend on the hardware; runtime does.

## 4. The model

Input function → our own BPE tokenizer → embedding (d=128) → 4 residual blocks (layer norm, then dilated gated convolution, kernel 5, dilations 1, 2, 4, 8) → max and mean pooling → small MLP → two logits. Trained from random initialisation, with no pretrained weights and no external data.

- **Tokenizer.** Trained on our training part only. It splits text into identifiers, numbers, operators and comment markers, then BPE (16,000 tokens). Functions come out at about 135 tokens on average. Only 0.12% of test rows exceed 512, against 10.6% for CodeBERT's tokenizer, so truncation nearly disappears.
- **Skipping padding.** The official harness pads every row to the longest one (512). Inside `forward` the model sorts the batch by length and runs it in groups of 100, each cut to its own longest row. This is 64% less compute, real compute rather than a counting trick, and works with the organizers' harness unchanged. Without it the model costs 20,602 GFLOPs.
- **Thresholds.** Chosen on validation, then shifted into the model's output bias, so the organizers' fixed 0.5 works. For the final model they are (0.49, 0.50), so this hardly changes anything.
- **Training.** 8 epochs, AdamW, learning rate 1e-3 with a warm-up, batch 128, seed 42, best epoch (7) by validation mean F1. Loss: half on true labels, half on a d=256 teacher's predictions (the teacher was trained on the same training split; the teacher's train predictions are in-sample).
- **FLOP counting.** The profiler skips fused attention kernels, embedding lookups and Conv1d. Ours uses Conv2d, which it counts (it agrees with our analytical formula to within 0.3%). CodeBERT's attention matrix products are not in its 2.67M either, so if anything the true gap is larger.

## 5. Results

Public test set, one model, run through the organizers' procedure.

| | Vuln P / R / F1 | SATD P / R / F1 | Mean F1 | GFLOPs | Runtime |
|---|---|---|---|---|---|
| CodeBERT baseline (organizers, T4) | 0.943 / 0.935 / **0.939** | 0.978 / 0.802 / 0.881 | 0.910 | 2,666,510 | 192.1 s (T4) |
| **Ours (final)** | 0.915 / 0.907 / 0.911 | 0.984 / 0.863 / **0.920** | **0.915** | **7,341** | 13.3 s (**CPU**, not comparable) |

95% bootstrap intervals for our model (1,000 resamples of the test rows): vulnerability 0.907–0.915, SATD 0.902–0.938, mean 0.906–0.925.
The baseline's vulnerability F1 (0.939) is outside our interval; its mean (0.910) is inside, and its SATD (0.881) is below ours.
(Our intervals assume the baseline's own numbers are exact; the baseline's predictions were not rerun here.)

Where the SATD misses are: 43 of the 505 SATD-positive test functions contain no comment at all, and the model finds 2% of those. Of the 462 that do contain one, it finds 94%. So our recall is limited mostly by rows where there is nothing to read.

**Score on the public test:** 0.6 × 0.9154 + 0.2 × (1 − r/1000) + 0.2 × (1 − 7,341/3,000,000), where r is T4 seconds. With the 13.3 s seen on CPU it is **0.9461**; at a pessimistic 60 s it is 0.937.
For the hidden set (twice the rows, about 14,700 GFLOPs) the GFLOP term is 0.199, against 0.000 for CodeBERT. The organizers say the hidden and public F1 differ by less than 0.5%, so the result should carry over; that is their statement, not something we tested.

## 6. What was tried (all on validation, seed 42 unless noted)

Validation mean F1 with thresholds tuned on the same split, so slightly optimistic.

| Model | Val mean F1 | GFLOPs (public test) | Verdict |
|---|---|---|---|
| **CNN d=128 distilled (final)** | **0.9176** | 7,341 | best score per compute |
| CNN d=256 | 0.9203 | 29,331 | higher F1, but 4× the compute; loses on the hidden-set projection |
| CNN d=128, plain, seed 42 / seed 43 | 0.9154 / 0.9152 | 7,341 | seeds agree to 0.0002 |
| CNN d=128, my custom weight init | 0.9106 | 7,341 | worse than PyTorch defaults; I had used it in the packaged model first |
| + 10% token dropout (custom init) | 0.9079 | | hurt (0.9033 without tuned thresholds; plain 0.9093 on the same init) |
| + layout tokens (custom init, token dropout) | 0.9058 | | no help |
| BERT-tiny, 4.4M parameters, fine-tuned 3 epochs | 0.8500 | 12,356 | worse. Its cost is fully padded; the CNN's would be 20,602 the same way |
| BERT-tiny int8 (dynamic) | 0.8357 vs 0.8363 fp32 (4,000 rows) | not counted | 18% faster on CPU; dynamic quantization has no GPU kernels |
| Shorter input, same trained model (d=128 plain): 512 / 384 / 256 / 128 / 64 tokens | 0.9154 / 0.9117 / 0.8807 / 0.7679 / 0.5368 | | shortening hurts a lot below 512 |

- **Selection rule, fixed before the distilled result existed:** highest 0.6 × F1 + 0.2 × (1 − 2 × GFLOPs / 3M) on validation (the hidden set has twice the GFLOPs; runtime ignored). Distilled d=128 scored 0.7496, d=256 0.7483, plain d=128 0.7483.
- A transformer of comparable size (2.6M parameters) was far behind a CNN after the same 2 epochs (0.816 against 0.901), but only one learning rate was tried, so treat that as preliminary.
- The d=256 result is one seed. Two d=128 seeds agreed, but that does not bound d=256's seed-to-seed spread.

![Accuracy against compute](figures/f1_vs_cost.png)

## 7. Things to be careful about

1. **T4 runtime is unmeasured.** Run `notebooks/colab_t4_eval.ipynb` on a T4. F1 and GFLOPs will match this report; the runtime number is new and belongs in the paper. A CPU result cannot stand in for it.
2. **The vulnerability F1 drop** needs an answer from the team. Options in section 8.
3. **We chose on validation many times.** About ten configurations were compared on the same 21,459 rows, and the thresholds come from those rows too, so validation numbers are a little optimistic. The test result (0.9154) is in line with them.
4. **Test was run twice for the final model.** The first run used a model with a bug: after training, predictions shifted slightly with the amount of padding (the layer norm has a learned bias, so padded positions leaked into the convolution). I found it because two evaluation paths disagreed by 0.0001. On validation the leak flipped 5 of 21,459 decisions, and the fix left the validation mean F1 unchanged (0.9176), so I adopted the fix on validation evidence and re-ran the test set once. Both test runs give 0.9154. The unit test now fails on the old code.
5. **Duplicates.** 386 of the 30,655 test functions also appear in the public train file (whitespace ignored). On the remaining 30,269 rows our mean F1 is 0.9157, so they do not inflate it.
6. **The dataset has formatting artifacts.** Functions that start with a newline are never SATD-positive in the training data (0 of 85,774; other rows about 3%), because the source collections were assembled differently. An option that gives the model layout tokens (`--whitespace`) made no difference on validation, so it is off. It is worth a sentence in the paper, as the same artifacts are visible to CodeBERT.
7. **A plain keyword rule beats our SATD output.** "TODO, FIXME, HACK or XXX inside a comment" scores SATD F1 0.9305 on validation, our model 0.9222, and the two combined with OR 0.9270 (mean F1 0.9176 for the model, 0.9200 with OR, 0.9218 with the rule alone as the SATD output). The exploration notebook reports the rule's test F1 as 0.935, against our 0.920. Caveats: the four keywords were picked on all of `train`, which includes our validation rows, so validation is optimistic for the rule; and using it needs our inference code to run (or the rule to be built into the model).
8. **If the organizers run their own loading code**, our model needs `trust_remote_code=True` and the Auto classes (two lines in their notebook). We should ask them to confirm that custom model code is allowed; their rules say a classifier may be of any kind, and preprocessing is allowed.
9. **Hardware:** training and runtime were on a 24-thread CPU (Intel i7-13700K); the GPU results of a retrain will not be bit-identical.

## 8. What I would do before 27 November

In order of value:

1. **Measure T4 runtime** (10 minutes; `notebooks/colab_t4_eval.ipynb`; needs the repo pushed or the zip uploaded).
2. **Ask the organizers** (their contact is in the rules notebook): do they run custom model code from our repository, and does "runtime" include our tokenization?
3. **Close the vulnerability gap**, which is the biggest remaining score item (matching the baseline's vulnerability F1 would be about +0.008 score) and the stated team rule. Cheap first steps on the current model:
   - Person 1: loss weighting (`--pos-weight sqrt` is already in `scripts/train.py`; it applies to both labels). Per-label thresholds are tuned already, so a threshold change alone will not close it.
   - A wider receptive field, because missed vulnerabilities cluster in short and very project-specific functions (vuln F1 0.80 for functions under 50 tokens, 0.73 for Chrome, 0.93 for Linux Kernel, on validation, exploratory model).
   - The d=256 teacher as the submission (val 0.9203, 29,331 GFLOPs) if the hidden-set score permits; and a larger distilled student.
4. **Use the comment keyword rule** (see 7.7): on validation it is worth about +0.002 to +0.004 mean F1 as an override or as the SATD output itself, at almost no cost. The cleanest way to keep "one model" is to build it in as an input flag (a token or feature the tokenizer adds when a keyword appears in a comment) and retrain; that still needs our own loading code. A `[SEP]`-style separation of comments and code is the next thing to try (Person 3). Choose between them on validation, not on test.
5. **Paper (2 to 4 pages):** sections 3 to 7 above cover the model, preprocessing, tuning and validation. Still needed: the T4 runtime, a link to the public repository with instructions, the final combined model, and the LICENSE.
6. **Reproducibility:** push the code (nothing here is committed), tag a release, test `bash scripts/reproduce_final.sh` once on a GPU.

## 9. How to reproduce

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest tests                       # 9 tests
bash scripts/reproduce_final.sh              # teacher, soft labels, student, test evaluation
python scripts/show_results.py --split val   # everything we logged, in results/ethanoy.csv
```

Seeds are 42 (43 for one control run). The validation split is fixed and its fingerprint is checked at load time. Training the teacher on this CPU took about 2.5 hours and each 128-dimensional model about 1 to 1.5 hours.
All logs, including failed runs, are in `models/logs/` (git-ignored): a paused d=256 run I killed by mistake, and exploratory runs that are not in the results CSV.
