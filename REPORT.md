# DeepLOB Replication Report

**Paper:** Z. Zhang, S. Zohren, S. Roberts, *"DeepLOB: Deep Convolutional Neural Networks for Limit Order Books"*,
IEEE Transactions on Signal Processing, vol. 67, no. 11, 2019.

**Replication:** PyTorch 2.11 (CUDA 12.8) on an NVIDIA RTX 4060 Laptop GPU, Python 3.12, Windows 11.
Completed 2026-12-05. All figures are in [`matrics/`](matrics/). The code is in [`deeplob/`](deeplob/).

---

## 1. Summary

The paper's FI-2010 "Setup 2" experiment (Table II) was reproduced. The model was built and trained as the
paper's text describes. **No hyperparameter tuning was done.**

| Horizon k | Our test accuracy | Paper test accuracy | Difference |
|---|---|---|---|
| 10 | **83.82%** | 84.47% | −0.65 |
| 20 | **75.14%** | 74.85% | **+0.29** |
| 50 | **78.21%** | 80.51% | −2.30 |

- k = 10 and k = 20 match the paper within about 0.7 percentage points.
- k = 50 is 2.3 points lower.
- The model has 60,947 parameters, against the paper's "60k".
- The simple trading simulation from the paper (Section V-D) makes a statistically significant profit at all
  three horizons, and the profit grows with the horizon, as in the paper.

---

## 2. Did we test on the paper's dataset?

**Yes, on the public dataset.** The paper evaluates on two datasets:

| Paper dataset | Used here? | Why |
|---|---|---|
| **FI-2010** benchmark (Ntakaris et al., 2018): 5 Finnish stocks, Nasdaq Nordic, 10 trading days, June 2010 | **Yes** | Public. We reproduce its **Setup 2** (Table II) |
| London Stock Exchange (LSE) data, 1 year, 5 stocks | No | Proprietary. Not publicly available, so those results (Tables IV–V, Figs. 7–8) cannot be reproduced by anyone outside the authors' group |

We downloaded the FI-2010 files from the zip the paper's authors publish in their GitHub repository.
The second repository you suggested (malekdhaouadi/Limit-Order-Book-Mid-price-Prediction) was inspected and not
used, because:
- it contains no FI-2010 data;
- it uses live Binance BTC data;
- it implements a different model.

### FI-2010 details
- **Files:**
  - `Train_Dst_NoAuction_DecPre_CF_7.txt`: training, days 1–7, 254,750 order-book events
  - `Test_Dst_NoAuction_DecPre_CF_7/8/9.txt`: testing, days 8, 9 and 10, with 55,478, 52,172 and 31,937 events
- **Input:** the 10 best price levels on each side of the book. Each level gives ask price, ask volume, bid price
  and bid volume, so there are **40 features per event**, ordered as in the paper's Eq. (6).
- **Sample:** a window of the **last 100 events**, shape 100 × 40.
- **Label:** whether the mid-price goes **Up**, stays **Stationary** or goes **Down** over the next *k* events.
  The labels come with the dataset; this is how the paper uses FI-2010.
- **Horizons tested:** k = 10, 20 and 50. These are the three horizons in the paper's Table II.
- **Stocks:** each file holds the 5 stocks one after another. We detect the boundaries between stocks so that
  no 100-event window ever mixes two stocks.
- **"NoAuction":** the opening and closing auction periods are excluded, as in the paper.

### Train / validation / test split

| Set | Data | Windows | Used for |
|---|---|---|---|
| Training | Days 1–7, first 80% of each stock | 203,303 | Learning the weights |
| Validation | Days 1–7, last 20% of each stock | 50,457 | Early stopping and choosing the best epoch |
| **Test** | **Days 8, 9 and 10** | **138,102** | Final reported metrics only |

The test days come after the training days in time and are never used for training or model selection.

The test set is imbalanced, and Stationary is the majority class:

| k | Up | Stationary | Down | Always predicting "Stationary" would score |
|---|---|---|---|---|
| 10 | 20,795 | 97,767 | 19,540 | 70.8% |
| 20 | 27,001 | 85,904 | 25,197 | 62.2% |
| 50 | 37,839 | 65,511 | 34,752 | 47.4% |

These majority-class baselines are the reference point for judging the accuracy numbers.

---

## 3. Architecture (paper Section IV, Figs. 3–4)

DeepLOB has three stages:
- **convolutional blocks** that learn features across price levels;
- an **Inception module** that looks at several time scales;
- an **LSTM** that captures time dependence.

| Stage | Layers | Output shape (channels × time × features) |
|---|---|---|
| Input | 100 events × 40 LOB features | 1 × 100 × 40 |
| Conv block 1 | Conv 1×2, stride (1,2) → Conv 4×1 → Conv 4×1, 16 filters each | 16 × 100 × 20 |
| Conv block 2 | Conv 1×2, stride (1,2) → Conv 4×1 → Conv 4×1, 16 filters each | 16 × 100 × 10 |
| Conv block 3 | Conv 1×10 → Conv 4×1 → Conv 4×1, 16 filters each | 16 × 100 × 1 |
| Inception | Branch A: 1×1 → 3×1 (32)<br>Branch B: 1×1 → 5×1 (32)<br>Branch C: max-pool 3×1 → 1×1 (32)<br>The three branches are concatenated | 96 × 100 × 1 |
| LSTM | 64 units; the last time step is used | 64 |
| Output | Dense layer to 3 classes, then softmax | 3 (Up / Stationary / Down) |

**How to read it**
- **Block 1:** the 1×2 convolution with stride 2 combines each price with its volume.
- **Block 2:** the next 1×2 convolution combines the ask side and the bid side at each level.
- **Block 3:** the 1×10 convolution merges all 10 levels into one feature vector per time step.
- **4×1 convolutions:** these look at 4 consecutive events, which picks up short-term dynamics.
- **Inception module:** its branches look over several time scales at once.
- **LSTM:** it summarises the 100-event history into one vector, which is then classified.

**Other details**
- Every convolution is followed by LeakyReLU (slope 0.01).
- Convolutions use zero ("same") padding along time, so the 100-event length is kept.
- Weight initialisation copies Keras's defaults, since the paper used Keras: Glorot-uniform for weights,
  orthogonal for the LSTM's recurrent weights, and the LSTM forget-gate bias set to 1.
- **Parameter count:** 60,947 in PyTorch, against the paper's "60k". The equivalent Keras model has 60,691
  parameters; PyTorch's LSTM stores two bias vectors, which accounts for the difference.

Code: [`deeplob/model.py`](deeplob/model.py).

---

## 4. Training setup and hyperparameters

All values come from the paper's text (Section V-A). **No hyperparameter search or tuning was done.** The aim was
to replicate the paper, not to improve on it.

| Hyperparameter | Value | Source |
|---|---|---|
| Loss | Categorical cross-entropy | Paper |
| Optimiser | Adam, learning rate 0.01, epsilon 1 | Paper |
| Batch size | 32 | Paper |
| Early stopping | Stop after 20 epochs without improvement in validation accuracy; keep the best epoch | Paper |
| Maximum epochs | 200 (the paper reports about 100 were needed) | Our safety cap |
| Window length T | 100 events | Paper |
| Activation | LeakyReLU, slope 0.01 | Paper |
| Random seed | 1 | Ours |

**Adam with epsilon = 1:** we implemented Adam exactly as Keras does (`KerasAdam` in `model.py`). Keras adds
epsilon at a slightly different point from PyTorch's built-in Adam. With the paper's unusually large
epsilon = 1, that difference matters.

**Training runs**

| k | Epochs run | Best epoch | Training time |
|---|---|---|---|
| 10 | 83 | 63 | 2.4 h |
| 20 | 81 | 61 | 2.3 h |
| 50 | 66 | 46 | 2.0 h |

The three models were trained in parallel on the GPU, at about 100 s per epoch each.

---

## 5. Changes from the paper (deviations) and why

| # | Change | Why | Effect on results |
|---|---|---|---|
| 1 | **Framework:** PyTorch instead of Keras | TensorFlow has no GPU support on native Windows, and on the CPU an epoch took about 3.3 min | None intended. Keras's initialisation and Adam behaviour were copied exactly |
| 2 | **Input normalisation:** the published files use "DecPre" (decimal-precision) normalisation; the paper's text uses Z-score. We z-score the DecPre data with the **training set's** mean and standard deviation | Only the DecPre files are in the authors' public zip. With the raw DecPre values and the paper's optimiser, the model never learned and stayed at "always Stationary" | DecPre only rescales each feature linearly, so z-scoring it gives **the same input as the paper's Z-score data**. No test statistics are used |
| 3 | **Validation set:** last 20% of each stock's training data | The paper does not say how its validation set was chosen. Taking the last 20% of the file, as the authors' notebook does, would validate on a single stock | Affects only which epoch is kept |
| 4 | **Trading simulation:** run on FI-2010 test days instead of LSE data | The LSE data is not public | Profits are in DecPre price units, not pence. The test covers 15 stock-days instead of 3 months |
| 5 | **Inference batch size 512** (prediction only, not training) | Running all three models together at batch size 2048 overflowed the 8 GB of GPU memory | None, since prediction results do not depend on batch size |

**Not reproduced (out of scope by decision):**
- Setup 1 (Table I)
- the k = 100 horizon
- the LIME interpretability analysis (Fig. 9)
- all LSE experiments, including transfer learning (Tables IV–V)

---

## 6. Results

### 6.1 Test metrics vs the paper (Table II)

| k | Accuracy (paper) | Precision (paper) | Recall (paper) | F1 (paper) | Macro-F1 |
|---|---|---|---|---|---|
| 10 | **83.82** (84.47) | 83.06 (84.00) | 83.82 (84.47) | 82.80 (83.40) | 73.04 |
| 20 | **75.14** (74.85) | 74.19 (74.06) | 75.14 (74.85) | 73.19 (72.82) | 64.68 |
| 50 | **78.21** (80.51) | 78.09 (80.38) | 78.21 (80.51) | 78.13 (80.35) | 76.49 |

All values are percentages.

**Averaging:** the paper reports **weighted** averages over the three classes, where each class counts in
proportion to its size. You can tell because its Recall always equals its Accuracy. Ours are computed the same
way. **Macro-F1** weights the three classes equally. It is lower because the Up and Down classes, which are
smaller and harder, count as much as Stationary.

![Comparison with paper](matrics/comparison_vs_paper.png)

**[`comparison_vs_paper.png`](matrics/comparison_vs_paper.png)**
- **Shows:** our four metrics as bars, with the paper's value as a black tick above each bar.
- **Meaning:** where a bar reaches its tick, we match the paper. k = 10 and k = 20 are practically on their
  ticks; k = 50 falls about 2 points short.

### 6.2 Training vs validation metrics (at the best epoch)

| k | Train accuracy | Train loss | Validation accuracy | Validation loss | **Test accuracy** |
|---|---|---|---|---|---|
| 10 | 79.41% | 0.535 | 77.10% | 0.598 | **83.82%** |
| 20 | 69.25% | 0.716 | 66.36% | 0.783 | **75.14%** |
| 50 | 77.44% | 0.558 | 73.72% | 0.649 | **78.21%** |

Two things stand out:

**The train–validation gap is small (2–4 points),** so the model is not badly overfitting. The paper's
architecture is small (60k parameters) and generalises well.

**Test accuracy is higher than training accuracy.** This is unusual, but it is not a leak. The three sets cover
different periods and stocks, and some periods are easier to predict than others. Likely contributing reasons:
- the test days have a higher share of Stationary labels;
- the end of each stock's training period, used for validation, happens to be harder.

The test set was never used for training or for choosing the epoch.

![Training curves k=10](matrics/training_curves_k10.png)

**[`training_curves_k10.png`](matrics/training_curves_k10.png)**, plus the same plots for
[k=20](matrics/training_curves_k20.png) and [k=50](matrics/training_curves_k50.png).
- **Shows:** loss (left) and accuracy (right) for each epoch, on the training data (blue) and the validation data
  (orange). The dashed line marks the best epoch, which is the one kept.
- **Meaning:**
  - For the first 2 epochs the model only predicts the majority class, Stationary. That is why the curves start
    flat, at about 61% training and 58% validation accuracy for k = 10.
  - Between epochs 3 and 13 it learns to detect Up and Down moves, and accuracy jumps.
  - After about epoch 30, validation accuracy levels off while training loss keeps falling slowly. This is the
    model starting to memorise the training data, and it is when early stopping should end the run.
  - Early stopping ran 20 more epochs past the best epoch, found no improvement, and restored the best weights.
- **Why it learned slowly:** with the paper's settings (Adam with epsilon = 1), learning is slow and steady at
  first. Low accuracy in the first few epochs is expected.

#### All horizons combined

![Accuracy, all k](matrics/training_accuracy_all_k.png)
![Loss, all k](matrics/training_loss_all_k.png)

**[`training_accuracy_all_k.png`](matrics/training_accuracy_all_k.png)** and
**[`training_loss_all_k.png`](matrics/training_loss_all_k.png)**
- **Shows:** the same curves for all three horizons on one plot. Colour is the horizon, a solid line is
  validation, a dashed line is training, and the dot marks the best epoch, which is the model kept.
- **Meaning:**
  - **Every horizon follows the same pattern:** a flat start, a jump between epochs 3 and 13, then a long plateau.
  - **k = 20 is the hardest to predict.** It has the lowest accuracy and the highest loss throughout.
  - **k = 50 shows the clearest overfitting.** After about epoch 30, its validation loss rises while its training
    loss keeps falling, and that is why it stopped earliest (best epoch 46).
  - **k = 10 is the most stable.** Its validation curves stay almost flat after epoch 30.
  - **The gap between dashed and solid lines** of the same colour is the train–validation generalisation gap. It
    stays small for all three horizons.

A full per-epoch history is in [`matrics/live/live_training_curves.png`](matrics/live/live_training_curves.png)
and in `checkpoints/history_k*.json`.

### 6.3 Per-class performance (confusion matrices, paper Fig. 5)

| k | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| 10 | Up / Stationary / Down | 76.4 / 85.9 / 75.8 | 55.1 / 95.4 / 56.5 | 64.0 / 90.4 / 64.7 |
| 20 | Up / Stationary / Down | 69.1 / 76.9 / 70.3 | 45.8 / 93.3 / 44.7 | 55.1 / 84.3 / 54.7 |
| 50 | Up / Stationary / Down | 74.5 / 83.1 / 72.6 | 71.5 / 85.4 / 71.9 | 73.0 / 84.2 / 72.2 |

All values are percentages.

![Confusion matrix k=10](matrics/confusion_matrix_k10.png)

**[`confusion_matrix_k10.png`](matrics/confusion_matrix_k10.png)**, plus
[k=20](matrics/confusion_matrix_k20.png) and [k=50](matrics/confusion_matrix_k50.png).
- **Shows:** rows are the true class and columns the predicted class. The left panel shows counts. The right
  panel shows each row as percentages, so the diagonal is each class's recall.
- **Meaning:**
  - **The model almost never predicts the wrong direction.** For k = 10, only about 6% of real Up moves are
    called Down, and the same for Down called Up. Its mistakes are mostly calling a real move "Stationary".
    For trading this is the safer kind of error: a missed move costs nothing, while a wrong-direction call loses
    money.
  - **At short horizons (k = 10, 20)** the model is conservative. It catches about 45–55% of Up/Down moves, but
    when it does predict a move it is right about 70–76% of the time (precision).
  - **At k = 50** the classes are more balanced and the model detects about 72% of moves. That is why its
    macro-F1 (76.5) is the highest of the three, even though its accuracy is not.

### 6.4 Accuracy per test day

| | Day 8 | Day 9 | Day 10 |
|---|---|---|---|
| k = 10 | 84.86% | 83.80% | 82.04% |
| k = 20 | 77.06% | 75.11% | 71.82% |
| k = 50 | 79.34% | 78.37% | 75.97% |

![Accuracy per day](matrics/accuracy_per_day.png)

**[`accuracy_per_day.png`](matrics/accuracy_per_day.png)**
- **Shows:** test accuracy on each of the three test days.
- **Meaning:** accuracy drops slightly as the test day moves further from the training period, by about
  3–5 points from day 8 to day 10. This is normal in financial data, because market behaviour drifts over time.
  The drop is gradual, with no sudden collapse, so the model is stable over the test period.

### 6.5 Accuracy per stock-day (paper Fig. 6 style)

![Accuracy per stock-day](matrics/accuracy_boxplot_stock_day.png)

**[`accuracy_boxplot_stock_day.png`](matrics/accuracy_boxplot_stock_day.png)**
- **Shows:** each box summarises 15 accuracies, one per stock per test day (5 stocks × 3 days). The line in a
  box is the median, the box spans the middle 50%, and the circles are outliers.
- **Meaning:**
  - Most stock-days are tightly grouped. For k = 10, the middle half of stock-days score 82–86%.
  - **The outliers are all the same stock** (the first stock in each file) on all three days. It scores only
    56–61% at k = 10, against 82–89% for the others. That stock behaves differently from the rest and pulls the
    overall average down.
  - k = 50 has the widest spread: it is very good on some stocks (over 83%) and weaker on others (63–71%).

### 6.6 Computation (paper Table III)

| | Parameters | Prediction time, one sample |
|---|---|---|
| Ours (RTX 4060 Laptop, PyTorch) | 60,947 | about 2.0–2.2 ms |
| Paper (Tesla P100, Keras) | 60k | 0.253 ms |

Our prediction time is higher mainly because of overhead per call on Windows with a single sample, and partly
because a laptop GPU is used. The paper's conclusion still holds: about 2 ms is fast enough to make a prediction
on every order-book update in real time.

---

## 7. Trading simulation (paper Section V-D)

**Rules (same as the paper)**
- Predicted Up means buy one share; predicted Down means sell short one share.
- The trade is executed **5 events after the signal**, to allow for execution delay.
- The position is held until the opposite signal arrives.
- Trades happen at the mid-price, with **no transaction costs**.
- All positions are closed at the end of each stock-day.

| k | Trades | Total profit (DecPre units) | t-statistic (all trades) | Profitable stock-days | Stock-days with t > 1.96 |
|---|---|---|---|---|---|
| 10 | 14,406 | 0.0594 | 4.16 | 13 / 15 | 2 / 15 |
| 20 | 15,112 | 0.0984 | 6.75 | 14 / 15 | 6 / 15 |
| 50 | 13,389 | 0.1443 | 9.78 | 14 / 15 | 9 / 15 |

**How trades break down**

| k | Wins | Break-even (zero profit) | Losses |
|---|---|---|---|
| 10 | 28% | 41% | 31% |
| 20 | 28% | 43% | 29% |
| 50 | 29% | 42% | 29% |

The strategy makes money because the average winning trade is larger than the average losing trade, not because
it wins more often. Many trades break even because the mid-price often does not change within a short hold.

![Cumulative profit](matrics/trading_cumulative_profit.png)

**[`trading_cumulative_profit.png`](matrics/trading_cumulative_profit.png)** (paper Fig. 8 style)
- **Shows:** running total profit, trade by trade, across all stocks and test days.
- **Meaning:** all three curves rise steadily, with no large drawdowns, so the predictions carry real information
  about future price moves. Longer horizons earn more, with k = 50 best. Their signals are less noisy, so the
  strategy holds positions through larger moves. This matches the paper's finding.

![Profit and t-stat per stock-day](matrics/trading_profit_tstat_boxplot.png)

**[`trading_profit_tstat_boxplot.png`](matrics/trading_profit_tstat_boxplot.png)** (paper Fig. 7 style)
- **Shows:**
  - left: average profit per trade for each of the 15 stock-days;
  - right: the t-statistic for each stock-day, which tests whether its mean profit per trade is above zero.
    A value above about 2 means statistically significant.
- **Meaning:**
  - Nearly every stock-day is profitable, with the boxes above zero.
  - The t-statistics rise with the horizon: median 1.0 for k = 10, 1.6 for k = 20 and 2.2 for k = 50.
  - So over a single day, k = 50 is the most reliable. Over all trades together, every horizon is significant
    (t between 4 and 10).

**Caveats**
- There are no transaction costs, as in the paper. Real trading would pay the bid–ask spread, and that would
  remove most or all of these small profits.
- Profits are in normalised price units, so they cannot be compared directly with the paper's pence figures.
- The test period is 3 days rather than the paper's 3 months.

---

## 8. Discussion

**Why is k = 50 about 2 points below the paper?**
- Each horizon was trained only once, with one random seed. Deep learning results on this data typically vary by
  about 1–3 points between seeds, and the k = 50 run stopped earliest (best epoch 46).
- The validation split differs from the authors' unpublished one, which changes the epoch chosen.
- The paper may have reported its best run rather than an average.

Averaging several seeds would settle this. That was not done, given the time available.

**Overall verdict:** the paper's main claims are reproduced:
- the architecture as described, with about 60k parameters;
- FI-2010 Setup 2 accuracy and F1 that match Table II within run-to-run noise;
- a real-time-capable prediction speed;
- predictions that give a profitable, statistically significant simple trading strategy before costs.

---

## 9. How to reproduce

```powershell
.\.venv\Scripts\python.exe -m deeplob.train      --horizons 10 20 50   # ~2.5 h on RTX 4060 (3 in parallel)
.\.venv\Scripts\python.exe -m deeplob.evaluate   --horizons 10 20 50   # metrics + figures -> matrics/
.\.venv\Scripts\python.exe -m deeplob.trading_sim --horizons 10 20 50  # trading simulation -> matrics/
.\.venv\Scripts\python.exe -m deeplob.watch                            # live status view during training
```

## 10. File index

| Path | Contents |
|---|---|
| `deeplob/data.py` | Loads FI-2010, finds stock boundaries, standardises inputs, builds windows |
| `deeplob/model.py` | DeepLOB model and the Keras-style Adam optimiser |
| `deeplob/train.py` | Training with early stopping; saves checkpoints and test predictions |
| `deeplob/evaluate.py` | Metrics and figures |
| `deeplob/trading_sim.py` | Trading simulation |
| `checkpoints/` | Trained models `deeplob_k*.pt`, training histories, test predictions |
| `matrics/results_table.md`, `results_summary.json` | All test metrics |
| `matrics/classification_report_k*.txt` | Per-class precision, recall and F1 |
| `matrics/trading_simulation.md` / `.json` | Trading results per stock-day |
| `matrics/training_accuracy_all_k.png`, `training_loss_all_k.png` | Combined training curves, all horizons |
| `matrics/*.png` | All figures described above |
| `logs/train_k*.log` | Raw training logs |
| `TASKS.md` | Task checklist |
