"""Live training status bar in the terminal (read-only; parses logs/train_k*.log).

Usage:  python -m deeplob.watch          # refreshes every 10 s, Ctrl+C to quit
"""
import re
import subprocess
import time
from datetime import datetime, timedelta

from deeplob.data import ROOT

LOGS = ROOT / "logs"
PAT = re.compile(r"k=(\d+) ep\s+(\d+) loss ([\d.]+) acc ([\d.]+) \| val_loss ([\d.]+) "
                 r"val_acc ([\d.]+).*?\((\d+)s\)")
PAPER = {10: 84.47, 20: 74.85, 50: 80.51}
PATIENCE, MAX_EP, W = 20, 200, 30


def bar(frac, width=W):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, m, t = [s.strip() for s in out.stdout.strip().split(",")]
        return f"GPU {u}% busy | {m}/{t} MiB"
    except Exception:
        return "GPU: n/a"


def render():
    lines = [f"DeepLOB training status   {datetime.now():%H:%M:%S}   {gpu()}", ""]
    for f in sorted(LOGS.glob("train_k*.log"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        txt = f.read_text(errors="ignore")
        rows = [m.groups() for m in PAT.finditer(txt)]
        k = int(re.findall(r"\d+", f.stem)[0])
        if not rows:
            lines += [f"k={k:<3} starting...", ""]
            continue
        ep = int(rows[-1][1])
        vals = [float(r[5]) for r in rows]
        best_i = max(range(len(vals)), key=vals.__getitem__)
        best_ep, since = int(rows[best_i][1]), ep - int(rows[best_i][1])
        sec = sum(int(r[6]) for r in rows[-3:]) / min(3, len(rows))
        test = re.search(r"TEST accuracy ([\d.]+)", txt)
        err = re.search(r"Traceback|Error", txt)
        if test:
            state = f"DONE  test acc {float(test.group(1)) * 100:.2f}%  (paper {PAPER.get(k, '-')}%)"
        elif err:
            state = "ERROR - check " + f.name
        else:
            eta = datetime.now() + timedelta(seconds=(PATIENCE - since) * sec)
            state = f"training, ~{sec:.0f}s/epoch, earliest finish ~{eta:%H:%M}"
        lines += [
            f"k={k:<3} {state}",
            f"  epochs     {bar(ep / 100)} {ep} (paper ~100, max {MAX_EP})",
            f"  val acc    {bar(vals[-1])} {vals[-1] * 100:5.2f}%  best {vals[best_i] * 100:.2f}% @ep{best_ep}"
            f"  | train acc {float(rows[-1][3]) * 100:.2f}%",
            f"  patience   {bar(since / PATIENCE)} {since}/{PATIENCE} epochs without improvement",
            "",
        ]
    lines.append("Early stopping ends a run after 20 epochs with no val-acc gain. Ctrl+C closes this view "
                 "(training keeps running).")
    return "\n".join(lines)


def main():
    try:
        while True:
            print("\033[2J\033[H" + render(), flush=True)
            time.sleep(10)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
