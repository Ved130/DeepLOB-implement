# DeepLOB replication: FI-2010 Setup 2 results

Normalisation: DecPre. Precision/Recall/F1 are **weighted** averages (this is what the paper reports, since its Recall equals its Accuracy). Macro-F1 is shown for reference.

| k | Accuracy % | Precision % | Recall % | F1 % | Macro-F1 % | Paper Acc / F1 | Best epoch |
|---|---|---|---|---|---|---|---|
| 10 | 83.82 | 83.06 | 83.82 | 82.80 | 73.04 | 84.47 / 83.40 | 63 / 83 |
| 20 | 75.14 | 74.19 | 75.14 | 73.19 | 64.68 | 74.85 / 72.82 | 61 / 81 |
| 50 | 78.21 | 78.09 | 78.21 | 78.13 | 76.49 | 80.51 / 80.35 | 46 / 66 |

## Computation (Table III)

| | Parameters | Forward pass, batch 1 (ms) |
|---|---|---|
| Ours (cuda) | 60,947 | 1.837 |
| Paper (Tesla P100) | 60k | 0.253 |
