"""Evaluate trained DeepLOB models and write all metrics + figures to matrics/.

Usage:  python -m deeplob.evaluate --horizons 10 20 50
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from deeplob.data import ROOT, CLASS_NAMES, TEST_DAYS, load_fi2010
from deeplob.model import DeepLOB

CKPT = ROOT / "checkpoints"
OUT = ROOT / "matrics"

# reference palette (dataviz skill): categorical slots 1-3, text inks, recessive grid
SERIES = {10: "#257de0", 20: "#f47230", 50: "#00b894", 100: "#6a4ce2", 30: "#008a17"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

# Paper Table II (Setup 2), DeepLOB row: accuracy, precision, recall, F1 (%)
PAPER = {10: (84.47, 84.00, 84.47, 83.40), 20: (74.85, 74.06, 74.85, 72.82),
         50: (80.51, 80.38, 80.51, 80.35)}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def metrics(y, p):
    out = {"accuracy": accuracy_score(y, p) * 100}
    for avg in ("weighted", "macro"):
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = pr * 100, rc * 100, f1 * 100
    return out


def plot_confusion(cm, k, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, norm in zip(axes, (False, True)):
        m = cm / cm.sum(1, keepdims=True) if norm else cm
        ax.imshow(m, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                v = m[i, j]
                txt = f"{v:.2%}" if norm else f"{int(v):,}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                        color="white" if v > m.max() * 0.55 else INK)
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(("Row-normalised" if norm else "Counts") + f"  (k={k})", color=INK)
        ax.tick_params(colors=INK2)
    fig.suptitle(f"DeepLOB confusion matrix, FI-2010 Setup 2 test, k={k}", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(hist, k, path):
    ep = hist["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, lab in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(ep, hist[key], color=SERIES[10], lw=2, label="train")
        ax.plot(ep, hist["val_" + key], color=SERIES[20], lw=2, label="validation")
        ax.axvline(hist["best_epoch"], color=INK2, ls="--", lw=1)
        ax.text(hist["best_epoch"], ax.get_ylim()[1], " best", color=INK2, va="top", fontsize=9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab}, k={k}")
        ax.legend(frameon=False)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history_all(hists: dict, key: str, ylabel: str, path):
    """One figure for all horizons: solid = validation, dashed = train, dot = best epoch (kept model)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, h in sorted(hists.items()):
        ep, b = h["epoch"], h["best_epoch"]
        ax.plot(ep, h[key], color=SERIES[k], lw=1.5, ls="--", label=f"k={k} train")
        ax.plot(ep, h["val_" + key], color=SERIES[k], lw=2, label=f"k={k} validation")
        ax.plot([b], [h["val_" + key][ep.index(b)]], "o", ms=8, color=SERIES[k],
                markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.plot([], [], "o", ms=8, color=INK2, markeredgecolor="white", label="best epoch (model kept)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} per epoch, all horizons (solid = validation, dashed = train)")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grouped(values: dict, ylabel, title, path, ref: dict | None = None):
    """values: {k: [v_metric1, ...]}; grouped bars (one series per horizon)."""
    names = ["Accuracy", "Precision", "Recall", "F1"]
    ks = list(values)
    w = 0.8 / len(ks)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, k in enumerate(ks):
        xs = np.arange(4) + (i - (len(ks) - 1) / 2) * w
        ax.bar(xs, values[k], w * 0.92, color=SERIES[k], label=f"ours k={k}")
        if ref and k in ref:
            ax.scatter(xs, ref[k], marker="_", s=400, color=INK, linewidths=2,
                       label="paper (Table II)" if i == 0 else None, zorder=3)
        for x, v in zip(xs, values[k]):
            ax.text(x, v - 6, f"{v:.1f}", ha="center", fontsize=8, color="white", fontweight="bold")
    ax.set_xticks(range(4), names)
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--norm", default="DecPre")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    _, test_days, segs = load_fi2010(args.norm)
    summary, seg_acc = {}, {}

    for k in args.horizons:
        z = np.load(CKPT / f"test_preds_k{k}.npz")
        hist = json.load(open(CKPT / f"history_k{k}.json"))
        y = np.concatenate([z[f"y_{d}"] for d in range(3)])
        p = np.concatenate([z[f"proba_{d}"].argmax(-1) for d in range(3)])
        m = metrics(y, p)
        m["per_day_accuracy"] = {TEST_DAYS[d]: float((z[f"proba_{d}"].argmax(-1) == z[f"y_{d}"]).mean() * 100)
                                 for d in range(3)}
        m["best_epoch"], m["epochs_trained"] = hist["best_epoch"], len(hist["epoch"])
        m["best_val_acc"] = hist["best_val_acc"] * 100
        m["n_test"] = int(len(y))
        m["test_class_dist"] = np.bincount(y, minlength=3).tolist()
        if k in PAPER:
            m["paper"] = dict(zip(["accuracy", "precision", "recall", "f1"], PAPER[k]))
        summary[k] = m

        # per stock-day accuracy (5 stocks x 3 days) -> Fig. 6-style boxplot
        accs = []
        for d, (x_te, _) in enumerate(test_days):
            ends = z[f"ends_{d}"]
            ok = z[f"proba_{d}"].argmax(-1) == z[f"y_{d}"]
            for a, b in segs["test"][d]:
                sel = (ends - 1 >= a) & (ends - 1 < b)
                if sel.sum() > 500:
                    accs.append(ok[sel].mean() * 100)
        seg_acc[k] = accs
        m["stock_day_accuracy"] = accs

        cm = confusion_matrix(y, p, labels=[0, 1, 2])
        m["confusion_matrix"] = cm.tolist()
        plot_confusion(cm, k, OUT / f"confusion_matrix_k{k}.png")
        plot_history(hist, k, OUT / f"training_curves_k{k}.png")
        with open(OUT / f"classification_report_k{k}.txt", "w") as fh:
            fh.write(f"DeepLOB FI-2010 Setup 2, horizon k={k}\n\n")
            fh.write(classification_report(y, p, target_names=CLASS_NAMES, digits=4))
        print(f"k={k}: acc {m['accuracy']:.2f}  P {m['precision_weighted']:.2f}  "
              f"R {m['recall_weighted']:.2f}  F1 {m['f1_weighted']:.2f}  (macro F1 {m['f1_macro']:.2f})")

    # --- combined training curves (all horizons in one figure per metric) ---
    hists = {k: json.load(open(CKPT / f"history_k{k}.json")) for k in args.horizons}
    plot_history_all(hists, "acc", "Accuracy", OUT / "training_accuracy_all_k.png")
    plot_history_all(hists, "loss", "Cross-entropy loss", OUT / "training_loss_all_k.png")

    # --- comparison figure vs paper ---
    ours = {k: [summary[k]["accuracy"], summary[k]["precision_weighted"],
                summary[k]["recall_weighted"], summary[k]["f1_weighted"]] for k in args.horizons}
    plot_grouped(ours, "%", "DeepLOB on FI-2010 Setup 2: ours (bars) vs paper Table II (ticks)",
                 OUT / "comparison_vs_paper.png", PAPER)

    # --- Fig. 6-style boxplot: accuracy per stock-day ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ks = list(seg_acc)
    bp = ax.boxplot([seg_acc[k] for k in ks], patch_artist=True, widths=0.5)
    for patch, k in zip(bp["boxes"], ks):
        patch.set_facecolor(SERIES[k])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color(INK)
    ax.set_xticks(range(1, len(ks) + 1), [f"k={k}" for k in ks])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Test accuracy per stock-day (5 stocks x 3 days)")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_boxplot_stock_day.png", dpi=150)
    plt.close(fig)

    # --- per-day accuracy ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.8 / len(ks)
    for i, k in enumerate(ks):
        xs = np.arange(3) + (i - (len(ks) - 1) / 2) * w
        vals = list(summary[k]["per_day_accuracy"].values())
        ax.bar(xs, vals, w * 0.92, color=SERIES[k], label=f"k={k}")
    ax.set_xticks(range(3), TEST_DAYS)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Test accuracy per day")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_per_day.png", dpi=150)
    plt.close(fig)

    # --- Table III: parameters & forward time ---
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepLOB().to(dev).eval()
    xb = torch.randn(1, 100, 40, device=dev)
    with torch.no_grad():
        for _ in range(50):
            model(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(500):
            model(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) / 500 * 1000
    n_params = sum(p.numel() for p in model.parameters())
    comp = {"params": n_params, "forward_ms_batch1": fwd_ms, "device": str(dev),
            "paper": {"params": "60k", "forward_ms": 0.253}}

    json.dump({"setup": "FI-2010 Setup 2 (train days 1-7, test days 8-10)",
               "normalisation": args.norm, "results": summary, "computation": comp},
              open(OUT / "results_summary.json", "w"), indent=1)

    lines = ["# DeepLOB replication: FI-2010 Setup 2 results", "",
             f"Normalisation: {args.norm}. Precision/Recall/F1 are **weighted** averages "
             "(this is what the paper reports, since its Recall equals its Accuracy). Macro-F1 is shown for reference.", "",
             "| k | Accuracy % | Precision % | Recall % | F1 % | Macro-F1 % | Paper Acc / F1 | Best epoch |",
             "|---|---|---|---|---|---|---|---|"]
    for k in args.horizons:
        s = summary[k]
        pp = f"{PAPER[k][0]:.2f} / {PAPER[k][3]:.2f}" if k in PAPER else "n/a"
        lines.append(f"| {k} | {s['accuracy']:.2f} | {s['precision_weighted']:.2f} | {s['recall_weighted']:.2f} | "
                     f"{s['f1_weighted']:.2f} | {s['f1_macro']:.2f} | {pp} | {s['best_epoch']} / {s['epochs_trained']} |")
    lines += ["", "## Computation (Table III)", "",
              "| | Parameters | Forward pass, batch 1 (ms) |", "|---|---|---|",
              f"| Ours ({dev}) | {n_params:,} | {fwd_ms:.3f} |", "| Paper (Tesla P100) | 60k | 0.253 |"]
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
