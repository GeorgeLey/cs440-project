# Context: our NLBSE'27 competition project

You're helping a team of three students with an entry for the NLBSE'27 tool competition (multitask code classification). This repo is our project. Read this whole message first, then look at the repo's current state (git log, branches, `results/*.csv`, `python scripts/show_results.py --sort score`) before suggesting or changing anything. We've been working for about two weeks, so the code may have moved on from what's described here. If the repo and this message disagree, trust the repo and tell me what's different.

## The competition

- **Task:** one model reads a C/C++ function (code plus its comments) and predicts two binary labels at once, in this order: **[Vulnerability, SATD]**.
  - Vulnerability: the function has a security weakness (buffer overflow, unchecked pointer, and so on).
  - SATD (self-admitted technical debt): a comment admits a shortcut, e.g. `// TODO: hack, fix later`. The organizers' GitHub repo calls this label **"MAT"**. It's the same thing.
- **The point of it:** the organizers want one model for both labels, because code and comments may help each other. Using that well is the research angle of our paper.
- **Links:**
  - Competition page: https://nlbse2027.github.io/tools/
  - Organizers' repo (baseline notebook, evaluation code): https://github.com/nlbse2027/code-comment-classification
  - Dataset: https://huggingface.co/datasets/NLBSE/nlbse27-code-comment-classification
  - Organizers' trained baseline: `NLBSE/nlbse27-code-comment-classification-baseline`

## Data

- Columns: `Projectname`, `Filepath`, `Function` (the model input), `Label` (`[vuln, satd]`).
- Splits:
  - `train`: 214,586 rows.
  - `test`: 30,655 rows. This is the *public* test set. The competition page calls it the "validation set".
  - A hidden test set of 61,311 rows is kept by the organizers and used for the final ranking.
- Preprocessing:
  - The organizers formatted functions with clang-format (LLVM style).
  - They removed functions longer than 500 tokens, counted with `cl100k_base` (a GPT tokenizer, not CodeBERT's). Some functions can still go over 512 CodeBERT tokens and get truncated.
- The labels are imbalanced: most rows are `[0,0]` and SATD-positive rows are rare.
- **Known data quirk:** in the dataset preview, some comments seem to have lost their `//` markers (e.g. `https:wg21.link`). Extracting comments by `//` and `/* */` may miss some. `notebooks/explore_data.ipynb` measures how often this happens.

## The baseline we need to beat

- The baseline is `microsoft/codebert-base` (about 125M parameters) with a two-output multi-label head (BCE loss), decision threshold 0.5, max length 512.
- Its scores on the public test set:

  | Label | Precision | Recall | F1 |
  |---|---|---|---|
  | Vulnerability | 0.943 | 0.935 | 0.939 |
  | SATD | 0.978 | 0.802 | 0.881 |
  | **Mean** | | | **0.910** |

- Its weak spot is **SATD recall**: it misses about 1 in 5 SATD functions.

## Scoring (this shapes every design decision)

```
score = 0.6 * mean_F1
      + 0.2 * max((1000 - runtime_s) / 1000, 0)
      + 0.2 * max((3,000,000 - GFLOPs) / 3,000,000, 0)
```

- 40% of the score rewards being fast and cheap at inference. A bigger model that gains a little F1 but runs much slower can lose overall.
- The organizers' evaluation, which `nlbse27/evaluate.py::official_evaluate` mirrors exactly:
  - tokenizes the whole set at once with `padding=True, truncation=True, max_length=512`
  - runs batches of 600 under `torch.autocast`
  - repeats each batch 10 times, timing the forward passes and counting FLOPs with `torch.profiler.profile(with_flops=True)`
  - divides the totals by the number of repetitions, then applies the sigmoid and threshold
- Runtime and GFLOPs are **totals over the whole evaluated set**, not per example. The hidden set is about twice the size of the public test set.
- Runtime depends on the GPU, so only compare runs made on the same GPU type.
- **Open question for the organizers:** do they run our inference code or theirs? Their evaluation pads the whole set to its longest function, so per-batch padding and similar speed tricks may or may not count. Don't count on them until we know.

## Deliverables and deadlines (Anywhere on Earth)

- **Submission: November 27, 2026.** It has two parts:
  - A 2–4 page paper in ICSE'27 format (not anonymized), covering:
    - the model architecture
    - the preprocessing
    - how we tuned the model on the training set
    - results on the public test set
    - a link to the code with documentation for replicating the results
  - Open-source code the organizers can rerun. Reproducibility is required for acceptance.
- Acceptance notification: December 11, 2026.
- Camera-ready paper: January 29, 2027.

## Team plan: three directions, one final model

The competition wants **one** model. Each person runs experiments in their own direction, and the best pieces get combined at the end.

1. **Person 1, SATD recall (accuracy).** Error analysis on SATD functions the model misses, class weighting (`--pos-weight sqrt|auto`), focal loss or oversampling, and per-label threshold tuning on the validation split (`--tune-thresholds`). Vulnerability F1 must not drop.
2. **Person 2, efficiency.** Profile the baseline, then try shorter `--max-length` (check the token-length distribution), smaller pretrained code encoders (check size and license), distillation from a fine-tuned CodeBERT, and int8 quantization or ONNX export. Plot F1 against cost.
3. **Person 3, combining code and comments.** Separate comments from code, compare input formats (`--text-fn comments_first`, separator tokens, two-branch encoders), add cheap keyword features (TODO/FIXME/HACK/XXX), and try weighting the two task losses differently. Check what each change costs in speed.

The original timeline:
- Week 1: shared setup.
- Week 2: independent experiments.
- **Week 3 (Nov 13–20, now): combine the best pieces and retrain.**
- Week 4 (Nov 20–27): freeze the model, write the paper and README, and check that it reproduces from a fresh clone.

If combining runs late, submit the best single-direction model rather than nothing.

## Repo layout and conventions

```
nlbse27/              shared package (pip install -e .)
  config.py           seed 42, model ids, LABEL_NAMES, MAX_LENGTH=512, QUICK_N=2000, paths, current_user()
  data.py             load_raw, make_split (10% of train, stratified on label pair), load_splits(quick=...), split_fingerprint
  evaluate.py         official_evaluate, predict_probs, compute_metrics, competition_score   <- change only by team agreement
  results.py          log_result -> results/<user>.csv (one file per person, no merge conflicts); load_results
  train.py            train_model(); saves best epoch by val mean F1 + nlbse_meta.json (text_fn, thresholds, settings)
  tuning.py           compute_pos_weight, tune_thresholds
  text.py             TEXT_FNS registry ("plain", "comments_first"); add new input formats here
scripts/              make_split.py, train.py, evaluate.py, show_results.py (all have --help, and --quick)
notebooks/explore_data.ipynb
tests/                pytest on fake data + tiny random model, no downloads
data/val_indices.json shared validation split (committed; fingerprint must match for everyone)
models/               git-ignored
```

- One branch per person (e.g. `p1-satd-recall`, `p2-efficiency`, `p3-code-comments`), merged into `main` through pull requests.
- Commit your results CSVs. Never commit models.
- `NLBSE_USER` (or `git config user.name`) labels whose results are whose.
- Pinned versions are in `requirements.txt`. PyTorch is installed separately for each machine.

## Rules to keep

- **Tune on the validation split and report on the public test split.** Never choose thresholds or settings by looking at test scores.
- Don't evaluate the organizers' baseline on our validation split. It was trained on all of `train`, so its scores there would be inflated.
- Use `--quick` runs to check that things work. Numbers for the paper come from full runs.
- Don't change `data.py`, `evaluate.py` or `results.py` without telling the team, because old results would no longer be comparable.
- Run `pytest` after changing shared code.
- Full fine-tuning needs an NVIDIA GPU. It takes hours even on one.

## How to help me

I'm still learning this area, so explain your reasoning in plain language and say *why* you suggest something, not only what to type. Keep the competition score in mind (accuracy **and** speed/compute) when you suggest changes. Make the smallest change that tests an idea, and keep everything reproducible: fixed seeds, settings recorded, commands that a teammate could rerun.

**My first request:** look at the repo and the logged results, tell me where we stand compared with the plan above, and suggest the most useful things to do this week before the November 27 deadline.
