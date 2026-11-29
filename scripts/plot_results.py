"""F1 against cost: validation mean F1 of each trained model vs the GFLOPs of one pass over the public test set.

Reads results/*.csv (training runs log val F1; scripts/profile_model.py logs GFLOPs). Writes figures/f1_vs_cost.png.
Example: python scripts/plot_results.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nlbse27.config import ROOT
from nlbse27.results import load_results

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"ours": "#2a78d6", "pretrained": "#eb6834"}

df = load_results()
val = df[(df.split == "val") & (~df.quick.astype(bool)) & df.parameters.notna()].drop_duplicates("experiment", keep="last").set_index("experiment")
prof = {e[len("profile_"):-len("_L512")]: g for e, g in zip(df.experiment, df.get("gflops", [])) if isinstance(e, str) and e.startswith("profile_") and e.endswith("_L512") and g == g}
NAMES = {"cnn_d128_n4_torch": "CNN d=128", "cnn_d128_n4_distill": "CNN d=128, distilled (final)",
         "cnn_d256_n4_torch": "CNN d=256", "bert_tiny": "BERT-tiny"}
OFFSET = {"cnn_d256_n4_torch": (-10, 7, "right"), "cnn_d128_n4_torch": (10, -10, "left")}
prof.setdefault("cnn_d128_n4_distill", prof.get("cnn_d128_n4_torch"))  # same architecture, same GFLOPs
pts = [(n, val.loc[n, "mean_f1"], prof[n], "pretrained" if n.startswith("bert") else "ours") for n in NAMES if n in val.index and prof.get(n)]


def draw(path, size=(7.2, 4.2), scale=1.0, title=True, bg=SURFACE, short=False, legend="lower right"):
    """scale < 1 shrinks markers, fonts and offsets for the column-width paper figure."""
    fig, ax = plt.subplots(figsize=size, dpi=200)
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
    for n, f1, g, kind in pts:
        ax.plot(g / 1e3, f1, "o", ms=9 * scale, color=COLORS[kind], mec=bg, mew=1.5 * scale, zorder=3)
        dx, dy, ha = OFFSET.get(n, (10, 3, "left"))
        ax.annotate(f"{NAMES[n]}: {f1:.3f}", (g / 1e3, f1), xytext=(dx * scale, dy * scale), textcoords="offset points",
                    fontsize=8 * scale, color=INK, ha=ha)
    ax.set_xlim(0, 33); ax.set_ylim(0.84, 0.93)
    ax.set_xlabel("thousand GFLOPs on the public test set" if short else
                  "thousand GFLOPs, one pass over the public test set (organizers' profiler)", color=MUTED, fontsize=9 * scale)
    ax.set_ylabel("validation mean F1" if short else "mean F1 on validation (tuned thresholds)", color=MUTED, fontsize=9 * scale)
    if title:
        ax.set_title("Accuracy against compute. CodeBERT baseline: 2,667 thousand GFLOPs (off scale)", color=INK, fontsize=10, loc="left")
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8 * scale)
    for kind, label in (("ours", "our CNN (from scratch, skips padding)"), ("pretrained", "pretrained, fine-tuned (pads to 512)")):
        ax.plot([], [], "o", ms=6 * scale, color=COLORS[kind], label=label)
    ax.legend(frameon=False, fontsize=8 * scale, labelcolor=INK, loc=legend)
    fig.tight_layout(); fig.savefig(path, facecolor=bg); plt.close(fig)


out = ROOT / "figures"; out.mkdir(exist_ok=True)
draw(out / "f1_vs_cost.png")
# Paper version: column width (3.5 in), no in-figure title (the caption says it), white background, vector.
draw(out / "f1_vs_cost.pdf", size=(3.5, 2.5), scale=0.8, title=False, bg="white", short=True, legend="center right")
print("wrote", out / "f1_vs_cost.png", "and .pdf with", len(pts), "models")
