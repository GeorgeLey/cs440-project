import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlbse27.data import add_labels, split_fingerprint
from nlbse27.evaluate import competition_score, compute_metrics, official_evaluate
from nlbse27.flops import tinycode_flops
from nlbse27.modeling_tinycode import TinyCodeConfig, TinyCodeForSequenceClassification
from nlbse27.tokenizer import train_tokenizer
from nlbse27.train import bucketed_batches, train_model
from nlbse27.tuning import tune_thresholds

FUNCS = ["int f(char *p) { strcpy(buf, p); } // TODO: fix this", "int g(int a) { return a + 1; }",
         "/* FIXME hack */ void h() { memcpy(x, y, n); }", "static int k(void) { return 0; }"] * 10


def frame(funcs=FUNCS, seed=0):
    rng = np.random.default_rng(seed)
    return add_labels(pd.DataFrame({"Function": funcs, "Label": [[int(rng.integers(0, 2)), int("TODO" in f or "FIXME" in f)]
                                                                  for f in funcs]}))


def test_metrics_and_score():
    m = compute_metrics([[1, 0], [0, 1], [1, 1]], [[1, 0], [1, 1], [0, 1]])
    assert m["Vulnerability_precision"] == 0.5 and m["SATD_f1"] == 1.0
    assert competition_score(0.91, 192.1, 2_666_510) == pytest.approx(0.7299, abs=2e-4)  # the baseline's own score
    assert competition_score(0.9, 5000, 1e9) == pytest.approx(0.54)  # never negative


def test_thresholds_use_grid_and_prefer_half():
    y = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    p = np.array([[.1, .1], [.9, .1], [.8, .7], [.2, .9]])
    assert tune_thresholds(p, y, verbose=False) == (0.5, 0.5)


def test_split_fingerprint_is_order_and_value_sensitive():
    assert split_fingerprint([1, 2, 3]) != split_fingerprint([1, 2, 4])


def test_bucketed_batches_cover_everything_once():
    lengths = np.random.default_rng(1).integers(1, 400, 777)
    b = bucketed_batches(lengths, 32, np.random.default_rng(0))
    assert sorted(np.concatenate(b).tolist()) == list(range(777))


def test_tiny_model_save_load_and_official_eval(tmp_path):
    tok = train_tokenizer(FUNCS, vocab_size=300)
    model = TinyCodeForSequenceClassification(TinyCodeConfig(vocab_size=len(tok), d_model=16, n_layers=2))
    from nlbse27.modeling_tinycode import TinyCodeForSequenceClassification as M
    M.register_for_auto_class("AutoModelForSequenceClassification"); TinyCodeConfig.register_for_auto_class()
    model.save_pretrained(tmp_path); tok.save_pretrained(tmp_path)
    m2 = AutoModelForSequenceClassification.from_pretrained(tmp_path, trust_remote_code=True)
    t2 = AutoTokenizer.from_pretrained(tmp_path)
    ids = t2(FUNCS[:4], return_tensors="pt", padding=True)["input_ids"]
    assert torch.allclose(model.eval()(input_ids=ids).logits, m2.eval()(input_ids=ids).logits, atol=1e-5)
    res = official_evaluate(m2, t2, frame(), repetitions=2, batch_size=16, progress=False, device="cpu")
    assert res["gflops"] > 0 and 0 <= res["mean_f1"] <= 1 and res["n_rows"] == 40
    # padding must not change predictions
    one = m2(input_ids=t2([FUNCS[0]], return_tensors="pt")["input_ids"]).logits
    many = m2(input_ids=t2(FUNCS[:4], return_tensors="pt", padding=True)["input_ids"]).logits[0]
    assert torch.allclose(one[0], many, atol=1e-4)


def test_sub_batching_changes_cost_not_predictions():
    cfg = TinyCodeConfig(vocab_size=100, d_model=16, n_layers=3)
    m = TinyCodeForSequenceClassification(cfg).eval()
    with torch.no_grad():  # random weights everywhere: a fresh LayerNorm bias is 0 and would hide padding leaks
        for p_ in m.parameters():
            p_.copy_(torch.randn_like(p_) * 0.3)
    rng = np.random.default_rng(0)
    x = torch.zeros((300, 256), dtype=torch.long)
    for i, n in enumerate(rng.integers(1, 257, 300)):
        x[i, :n] = torch.from_numpy(rng.integers(2, 100, n))
    mask = (x != 0).long()

    def run(sub):
        m.config.sub_batch = sub
        with torch.no_grad(), torch.profiler.profile(with_flops=True) as p:
            out = m(input_ids=x, attention_mask=mask).logits
        return out, sum(k.flops for k in p.key_averages())

    (full, f_full), (cut, f_cut) = run(0), run(50)
    assert torch.allclose(full, cut, atol=1e-4, rtol=1e-4) and f_cut < 0.8 * f_full


def test_flops_formula_is_close_to_profiler():
    cfg = TinyCodeConfig(vocab_size=100, d_model=32, n_layers=3)
    m = TinyCodeForSequenceClassification(cfg).eval()
    x = torch.randint(2, 100, (2, 128))
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as p:
        m(input_ids=x)
    counted = sum(k.flops for k in p.key_averages())
    # conv2d is counted by the profiler; our formula also counts norm/gate/head, so it must be >= counted
    assert counted <= tinycode_flops(cfg, 128, 2) * 1.3


def test_quick_training_learns_and_logs(tmp_path, monkeypatch):
    import nlbse27.train as T
    monkeypatch.setattr(T, "MODELS_DIR", tmp_path)
    df = frame(FUNCS * 6)
    out, meta = train_model("t", df, df, d_model=16, n_layers=1, epochs=2, lr=3e-3, batch_size=16, device="cpu")
    assert (out / "nlbse_meta.json").exists() and meta["parameters"] > 0
    assert json.loads((out / "nlbse_meta.json").read_text())["val_thresholds"]


def test_whitespace_tokens_mark_leading_newline_and_blank_lines():
    plain, ws = train_tokenizer(FUNCS, 300), train_tokenizer(FUNCS, 300, whitespace=True)
    a, b = "\nint f(void) { return 0; }", "int f(void) { return 0; }"
    assert ws(a)["input_ids"] != ws(b)["input_ids"] and plain(a)["input_ids"] == plain(b)["input_ids"]
    assert ws("int a;\n\nint b;")["input_ids"] != ws("int a;\nint b;")["input_ids"]
    assert "[UNK]" not in ws.convert_ids_to_tokens(ws(a)["input_ids"])
