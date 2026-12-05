"""Train DeepLOB on FI-2010 Setup 2 (paper Section V-A / V-B).

Paper settings: categorical cross-entropy, Adam(lr=0.01, epsilon=1), batch 32,
early stopping when validation accuracy has not improved for 20 epochs (~100 epochs on FI-2010).
Validation = last 20% (chronological) of the 7 training days.

Usage:  python -m deeplob.train --horizons 10 20 50
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from deeplob.data import ROOT, HORIZONS, T_WINDOW, load_fi2010, window_ends
from deeplob.model import DeepLOB, KerasAdam

CKPT_DIR = ROOT / "checkpoints"
OFFS = None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gather(x_dev, ends_dev):
    """Build (B, 100, 40) windows on the GPU from end indices."""
    global OFFS
    if OFFS is None or OFFS.device != x_dev.device:
        OFFS = torch.arange(-T_WINDOW, 0, device=x_dev.device)
    return x_dev[ends_dev[:, None] + OFFS[None, :]]


@torch.no_grad()
def predict_proba(model, x_dev, ends, bs=512):
    model.eval()
    ends_dev = torch.as_tensor(ends, device=x_dev.device)
    out = [F.softmax(model(gather(x_dev, ends_dev[i:i + bs])), -1) for i in range(0, len(ends), bs)]
    return torch.cat(out).cpu().numpy()


def train_horizon(k, data, args, device):
    (x_tr, y_tr), test_days, segs = data
    col = HORIZONS[k]
    # Train file is stock-major (7 days of stock 1, then stock 2, ...). Validation = last 20%
    # (chronological) of EACH stock; windows never cross a stock boundary.
    tr_ends, va_ends = [], []
    for a, b in segs["train"]:
        split = a + int(np.floor((b - a) * 0.8))
        tr_ends.append(window_ends(a, split))
        va_ends.append(window_ends(split, b))
    tr_ends, va_ends = np.concatenate(tr_ends), np.concatenate(va_ends)

    x_dev = torch.as_tensor(x_tr, device=device)
    y_dev = torch.as_tensor(y_tr[:, col], device=device)
    y_va = y_tr[va_ends - 1, col]

    seed_all(args.seed)
    model = DeepLOB().to(device)
    opt = KerasAdam(model.parameters(), lr=args.lr, eps=args.eps)
    print(f"\n=== k={k} | train windows {len(tr_ends)} | val windows {len(va_ends)} | "
          f"params {sum(p.numel() for p in model.parameters())}")

    hist = {"epoch": [], "loss": [], "acc": [], "val_loss": [], "val_acc": [], "time_s": []}
    best_acc, best_ep, best_state, wait = -1.0, 0, None, 0
    tr_ends_dev = torch.as_tensor(tr_ends, device=device)
    for ep in range(1, args.max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = tr_ends_dev[torch.randperm(len(tr_ends_dev), device=device)]
        tot_loss = torch.zeros((), device=device)
        tot_corr = torch.zeros((), device=device)
        for i in range(0, len(perm), args.batch_size):
            e = perm[i:i + args.batch_size]
            xb, yb = gather(x_dev, e), y_dev[e - 1]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.detach() * len(e)
            tot_corr += (logits.argmax(-1) == yb).sum()
        p_va = predict_proba(model, x_dev, va_ends)
        val_loss = float(-np.log(np.clip(p_va[np.arange(len(y_va)), y_va], 1e-12, None)).mean())
        val_acc = float((p_va.argmax(-1) == y_va).mean())
        hist["epoch"].append(ep)
        hist["loss"].append(float(tot_loss) / len(perm))
        hist["acc"].append(float(tot_corr) / len(perm))
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["time_s"].append(time.time() - t0)
        improved = val_acc > best_acc
        if improved:
            best_acc, best_ep, wait = val_acc, ep, 0
            best_state = {n_: v.detach().clone() for n_, v in model.state_dict().items()}
        else:
            wait += 1
        print(f"k={k} ep {ep:3d} loss {hist['loss'][-1]:.4f} acc {hist['acc'][-1]:.4f} | "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} {'*' if improved else ''} "
              f"({hist['time_s'][-1]:.0f}s)", flush=True)
        if wait >= args.patience:
            print(f"k={k}: early stop at epoch {ep}, best epoch {best_ep} (val_acc {best_acc:.4f})")
            break

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CKPT_DIR / f"deeplob_k{k}.pt")
    with open(CKPT_DIR / f"history_k{k}.json", "w") as fh:
        json.dump({"best_epoch": best_ep, "best_val_acc": best_acc, **hist}, fh, indent=1)

    # test predictions per day (each day file windowed separately)
    preds = {}
    for d, (x_te, y_te) in enumerate(test_days):
        seg_d = segs["test"][d]
        ends = np.concatenate([window_ends(a, b) for a, b in seg_d])
        p = predict_proba(model, torch.as_tensor(x_te, device=device), ends)
        preds[f"proba_{d}"] = p
        preds[f"y_{d}"] = y_te[ends - 1, col]
        preds[f"ends_{d}"] = ends
    np.savez(CKPT_DIR / f"test_preds_k{k}.npz", **preds)
    acc = np.mean(np.concatenate([preds[f"proba_{d}"].argmax(-1) == preds[f"y_{d}"] for d in range(3)]))
    print(f"k={k}: TEST accuracy {acc:.4f} | max GPU mem reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB" if device.type == "cuda" else f"k={k}: TEST accuracy {acc:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--norm", default="DecPre")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    data = load_fi2010(args.norm)
    for k in args.horizons:
        train_horizon(k, data, args, device)


if __name__ == "__main__":
    main()
