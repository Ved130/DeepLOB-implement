"""Simple trading simulation (paper Section V-D) on the FI-2010 test days.

Rules (as in the paper):
  * signals {-1, 0, +1} from the predicted class (Down, Stationary, Up)
  * +1 at time t -> buy mu = 1 share at time t+5 (5-event delay for slippage);
    hold until a -1 appears, then sell. The same rule applies to short selling (on -1: short,
    hold until +1). Signal 0 -> do nothing.
  * trades at the mid-price, no transaction costs (as in the paper)
  * all positions are closed at the end of each stock-day (no overnight positions)

Differences from the paper: FI-2010 replaces the LSE data, so there are 5 Finnish stocks x 3 test days.
Prices are DecPre-normalised (raw price / 10^k), so profits are in DecPre price units, not GBX.
Each FI-2010 day file concatenates the 5 stocks; boundaries are detected by mid-price jumps.

Usage:  python -m deeplob.trading_sim --horizons 10 20 50
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from deeplob.data import ROOT, TEST_DAYS, load_fi2010, mid_price
from deeplob.evaluate import CKPT, INK, INK2, OUT, SERIES, style

DELAY = 5
CLASS_TO_SIGNAL = np.array([+1, 0, -1])        # Up, Stationary, Down


def simulate(signal: np.ndarray, price: np.ndarray, delay: int = DELAY) -> list[float]:
    """signal[t], price[t] for one stock-day. Returns the profit of each completed trade."""
    n = len(price)
    pos, entry, trades = 0, 0.0, []
    for t in range(n - delay):
        s = signal[t]
        if s == 0 or s == pos:
            continue
        px = price[t + delay]
        if pos != 0:                              # close the existing position
            trades.append(pos * (px - entry))
        pos, entry = s, px                        # open in the new direction
    if pos != 0:                                  # end of day: flatten at the last price
        trades.append(pos * (price[-1] - entry))
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--norm", default="DecPre")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    _, test_days, segs = load_fi2010(args.norm, raw_prices=True)

    results, per_k_trades = {}, {}
    for k in args.horizons:
        z = np.load(CKPT / f"test_preds_k{k}.npz")
        rows, all_trades = [], []
        for d, (x_te, _) in enumerate(test_days):
            ends = z[f"ends_{d}"]
            sig_full = np.zeros(len(x_te), dtype=np.int64)
            sig_full[ends - 1] = CLASS_TO_SIGNAL[z[f"proba_{d}"].argmax(-1)]
            mp = mid_price(x_te)
            for s_i, (a, b) in enumerate(segs["test"][d]):
                if b - a < 1000:
                    continue
                tr = np.array(simulate(sig_full[a:b], mp[a:b]))
                total = float(tr.sum()) if len(tr) else 0.0
                t_stat = float(stats.ttest_1samp(tr, 0.0).statistic) if len(tr) > 2 else float("nan")
                rows.append({"day": TEST_DAYS[d], "stock": f"Stock {s_i + 1}", "n_trades": int(len(tr)),
                             "profit": total, "profit_per_trade": total / max(len(tr), 1),
                             "t_stat": t_stat, "win_rate": float((tr > 0).mean()) if len(tr) else 0.0})
                all_trades.append(tr)
        trades = np.concatenate(all_trades)
        per_k_trades[k] = trades
        results[k] = {"stock_days": rows, "total_profit": float(trades.sum()), "n_trades": int(len(trades)),
                      "mean_profit_per_trade": float(trades.mean()),
                      "t_stat_all_trades": float(stats.ttest_1samp(trades, 0.0).statistic),
                      "win_rate": float((trades > 0).mean())}
        print(f"k={k}: trades {len(trades)}, total profit {trades.sum():.4f}, "
              f"t-stat {results[k]['t_stat_all_trades']:.2f}, win-rate {results[k]['win_rate']:.2%}")

    json.dump({"note": "FI-2010 test days 8-10, mid-price trades, mu=1, 5-event delay, no costs; "
                       f"prices in {args.norm} units", "results": results},
              open(OUT / "trading_simulation.json", "w"), indent=1)

    ks = list(results)
    # Fig. 7-style: normalised daily profit and t-stats per stock-day
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, lab in ((axes[0], "profit_per_trade", "Profit per trade (DecPre units)"),
                         (axes[1], "t_stat", "t-statistic of trade profits")):
        data = [[r[key] for r in results[k]["stock_days"]] for k in ks]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        for patch, k in zip(bp["boxes"], ks):
            patch.set_facecolor(SERIES[k])
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color(INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(1, len(ks) + 1), [f"k={k}" for k in ks])
        ax.set_ylabel(lab)
        ax.set_title(lab + " per stock-day")
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "trading_profit_tstat_boxplot.png", dpi=150)
    plt.close(fig)

    # Fig. 8-style: cumulative profit across the test period
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in ks:
        cum = np.cumsum(per_k_trades[k])
        if len(cum) == 0:
            continue
        ax.plot(np.arange(1, len(cum) + 1), cum, color=SERIES[k], lw=2, label=f"k={k}")
        ax.text(len(cum), cum[-1], f" k={k}", color=INK2, va="center", fontsize=9)
    ax.set_xlabel("Trade number (test days 8-10, all stocks)")
    ax.set_ylabel("Cumulative profit (DecPre units)")
    ax.set_title("Cumulative profit of the simple trading simulation")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "trading_cumulative_profit.png", dpi=150)
    plt.close(fig)

    lines = ["# Trading simulation (paper Section V-D) on FI-2010 test days", "",
             "mu = 1 share, entry/exit 5 events after the signal, mid-price, no transaction costs, "
             f"flat at the end of each stock-day. Prices are {args.norm}-normalised, so profits are not in GBX.", "",
             "| k | Trades | Total profit | Mean profit/trade | t-stat (all trades) | Win rate |",
             "|---|---|---|---|---|---|"]
    for k in ks:
        r = results[k]
        lines.append(f"| {k} | {r['n_trades']} | {r['total_profit']:.4f} | {r['mean_profit_per_trade']:.6f} | "
                     f"{r['t_stat_all_trades']:.2f} | {r['win_rate']:.2%} |")
    (OUT / "trading_simulation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
