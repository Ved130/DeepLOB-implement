"""Live training progress -> matrics/live/ (parses logs/train_k*.log; safe to run while training).

Usage:  python -m deeplob.live_progress            # one refresh
        python -m deeplob.live_progress --every 300 # refresh every 5 minutes until all runs finish
"""
import argparse
import re
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deeplob.data import ROOT
from deeplob.evaluate import INK2, SERIES, style

LOGS = ROOT / "logs"
OUT = ROOT / "matrics" / "live"
PAT = re.compile(r"k=(\d+) ep\s+(\d+) loss ([\d.]+) acc ([\d.]+) \| val_loss ([\d.]+) val_acc ([\d.]+)")


def parse():
    runs = {}
    for f in sorted(LOGS.glob("train_k*.log")):
        txt = f.read_text(errors="ignore")
        rows = [tuple(float(v) for v in m.groups()) for m in PAT.finditer(txt)]
        if rows:
            k = int(rows[0][0])
            done = re.search(r"TEST accuracy ([\d.]+)", txt)
            runs[k] = {"rows": rows, "test_acc": float(done.group(1)) if done else None}
    return runs


def refresh():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = parse()
    if not runs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, r in sorted(runs.items()):
        ep = [row[1] for row in r["rows"]]
        axes[0].plot(ep, [row[5] for row in r["rows"]], color=SERIES[k], lw=2, label=f"k={k} val")
        axes[0].plot(ep, [row[3] for row in r["rows"]], color=SERIES[k], lw=1, ls="--", label=f"k={k} train")
        axes[1].plot(ep, [row[4] for row in r["rows"]], color=SERIES[k], lw=2, label=f"k={k} val")
        axes[1].plot(ep, [row[2] for row in r["rows"]], color=SERIES[k], lw=1, ls="--", label=f"k={k} train")
    for ax, lab in zip(axes, ("Accuracy", "Cross-entropy loss")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab}: live training progress")
        ax.legend(frameon=False, fontsize=8, ncol=3)
        style(ax)
    fig.text(0.99, 0.01, f"updated {datetime.now():%Y-%m-%d %H:%M}", ha="right", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "live_training_curves.png", dpi=130)
    plt.close(fig)

    lines = [f"# Live training progress (updated {datetime.now():%Y-%m-%d %H:%M})", "",
             "Validation = last 20% of each stock in the training days. Test metrics appear in `matrics/` "
             "when a run finishes.", "",
             "| k | Epoch | Train acc | Val acc | Best val acc (epoch) | Epochs since best | Status |",
             "|---|---|---|---|---|---|---|"]
    for k, r in sorted(runs.items()):
        rows = r["rows"]
        best = max(rows, key=lambda x: x[5])
        status = f"done, test acc {r['test_acc']:.4f}" if r["test_acc"] is not None else "training"
        lines.append(f"| {k} | {int(rows[-1][1])} | {rows[-1][3]:.4f} | {rows[-1][5]:.4f} | "
                     f"{best[5]:.4f} ({int(best[1])}) | {int(rows[-1][1] - best[1])} / 20 | {status} |")
    (OUT / "live_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all(r["test_acc"] is not None for r in runs.values()) and len(runs) >= 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=0)
    args = ap.parse_args()
    while True:
        finished = refresh()
        if not args.every or finished:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
