# DeepLOB Replication — Task List

Paper: Zhang, Zohren, Roberts, *"DeepLOB: Deep Convolutional Neural Networks for Limit Order Books"*,
IEEE Trans. Signal Processing, vol. 67, no. 11, 2019.

Status legend: `[ ]` todo · `[x]` done · `[~]` partial / deviation noted

## User decisions (2026-12-04)
- **Config: follow the paper text only** (not the authors' GitHub notebooks).
- **Compute: PyTorch + CUDA on the RTX 4060** (TensorFlow has no GPU support on native Windows).
- **Extra experiment: trading simulation (Sec. V-D).**
- **Data:** the second repo (malekdhaouadi/Limit-Order-Book-Mid-price-Prediction) was inspected
  and is not usable: it has no FI-2010 data, uses live Binance BTC data, and a different
  CNN-LSTM-attention model with a double-softmax bug. → Use the FI-2010 DecPre files.

---

## 0. Environment verification
- [x] Python 3.12.0 venv at `.venv`
- [x] Verified versions & compatibility: tensorflow 2.22.0, keras 3.16.0, numpy 2.5.5, pandas 3.1.2,
  scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, scipy 1.18.1, lime 0.2.0.1.
  Smoke test passed and there were no conflicts, so nothing was uninstalled.
- [x] GPU: TF ≥ 2.11 cannot use the GPU on native Windows (the CPU benchmark was ~3.3 min/epoch).
- [x] Installed **torch 2.11.0+cu128** → CUDA works on the RTX 4060; `pip check` reports no broken requirements.
- [x] GPU speed: ~35 s/epoch (one run alone), ~92 s/epoch with 3 runs in parallel.

## 1. Data (FI-2010, the paper's public benchmark)
- [x] LSE data (Sec. V-C) is proprietary → not replicable.
- [x] Downloaded FI-2010 NoAuction from the authors' repo zip → `data/`:
  `Train_Dst_NoAuction_DecPre_CF_7.txt` (days 1–7), `Test_Dst_NoAuction_DecPre_CF_{7,8,9}.txt` (days 8, 9, 10)
  = **Setup 2**.
- [~] Deviation: the paper text says Z-score; the zip only has **DecPre** (which the authors' own code uses;
  the paper says the difference is "subtle"). `--norm ZScore` works if those files are put in `data/`.
- [x] First 40 rows = LOB in the paper's Eq. (6) order; last 5 rows = labels for k = 10, 20, 30, 50, 100.
  {1,2,3} → {Up, Stationary, Down}.
- [x] Windows of 100 events × 40 features; label = label at the last event of the window.
- [x] Found: each file is **5 stocks concatenated** (the train file is stock-major). Stock boundaries
  are detected from mid-price jumps (5 per day verified). Windows never cross stocks.
- [x] **Input standardisation (fix):** with raw DecPre inputs (values ~0.01–0.2) and the paper's optimiser
  (Adam lr 0.01, eps 1 ≈ momentum-SGD) the model stayed at the majority class. DecPre is a per-feature linear
  rescaling, so z-scoring it with **training-file** mean/std equals the paper's Z-score input (Sec. III-C).
  After the fix, k=10 reaches 75.8% test accuracy in 4 epochs. No test statistics are used.
- [~] Validation split (not specified in the paper): last 20% of **each stock's** chronological series.
  (The authors' notebook takes the last 20% of the file, which is only stock 5.)

## 2. Model (Sec. IV, Fig. 3 & 4): paper config
- [x] 3 conv blocks: [1×2 s(1,2)]→[4×1]→[4×1], [1×2 s(1,2)]→[4×1]→[4×1], [1×10]→[4×1]→[4×1]; 16 filters,
  zero padding in time, LeakyReLU(0.01)
- [x] Inception@32: [1×1→3×1], [1×1→5×1], [maxpool 3×1→1×1] → concat 96
- [x] LSTM(64) → Dense(3) → softmax
- [x] Params: Keras build 60,691 / PyTorch 60,947 (PyTorch's LSTM has 2 bias vectors) ≈ paper "60k" ✔
- [x] Keras default init (Glorot-uniform, orthogonal recurrent, forget bias 1)
- [x] Adam implemented exactly as in Keras (`KerasAdam`): with eps = 1 the epsilon placement matters

## 3. Training (Sec. V-A)
- [x] Cross-entropy, Adam lr = 0.01, eps = 1, batch 32, early stopping on val accuracy with patience 20
  (max 200 epochs), restore best weights, seed 1
- [x] Trained k = 10, 20, 50 (3 runs in parallel, ~100 s/epoch, 2.7 GB VRAM; logs in `logs/`).
  Early stop: k=10 ep 83 (best 63), k=20 ep 81 (best 61), k=50 ep 66 (best 46); finished 2026-12-05
- [x] Earlier attempt aborted: 3 runs used 7.9 GB VRAM → WDDM paging (400 s/epoch); fixed with eval batch 512 (776 MiB/run)

## 4. Evaluation → `matrics/`
- [x] Pipeline written & smoke-tested (`deeplob/evaluate.py`)
- [x] Accuracy, weighted P/R/F1 (paper's averaging: its Recall = Accuracy), macro P/R/F1
- [x] Comparison vs Table II, confusion matrices (Fig. 5), training curves, per-day accuracy,
  stock-day accuracy boxplot (Fig. 6 style), classification reports, Table III (params / forward time)
- [x] `results_summary.json`, `results_table.md`

## 5. Trading simulation (Sec. V-D) → `matrics/`
- [x] Script written & smoke-tested (`deeplob/trading_sim.py`): mu = 1, enter 5 events after the signal,
  hold until the opposite signal, mid-price, no costs, flat at the end of each stock-day
- [x] Run on the trained models: Fig. 7-style boxplots (profit/trade, t-stat), Fig. 8-style cumulative profit
- [~] Profits are in DecPre price units (not GBX); 15 stock-days instead of LSE's 3 months

## 6. Not done (by decision / not possible)
- Setup 1 (Table I), LIME (Fig. 9), LSE experiments and transfer learning (Table IV)

## 7. Deliverables
- [x] `deeplob/` code, `data/`, `README.md`
- [x] `checkpoints/` final models, `matrics/` final metrics + figures

## 8. Results (FI-2010 Setup 2, test days 8-10)
| k | Acc % (paper) | Precision % (paper) | Recall % (paper) | F1 % (paper) |
|---|---|---|---|---|
| 10 | 83.82 (84.47) | 83.06 (84.00) | 83.82 (84.47) | 82.80 (83.40) |
| 20 | 75.14 (74.85) | 74.19 (74.06) | 75.14 (74.85) | 73.19 (72.82) |
| 50 | 78.21 (80.51) | 78.09 (80.38) | 78.21 (80.51) | 78.13 (80.35) |

Trading simulation: positive cumulative profit for all horizons; t-stat over all trades 4.16 / 6.75 / 9.78 (k=10/20/50).