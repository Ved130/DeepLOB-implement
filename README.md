# DeepLOB replication (PyTorch, FI-2010)

This is a replication of Zhang, Zohren & Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order
Books*, IEEE TSP 2019. It follows the paper text for the architecture and training settings. See `TASKS.md`
for the task list, decisions and deviations.

## Layout
```
deeplob/data.py         FI-2010 loading, windowing (100 x 40), stock-boundary detection
deeplob/model.py        DeepLOB (paper config, ~60k params) + Keras-exact Adam
deeplob/train.py        training (Adam lr=0.01 eps=1, batch 32, early stop patience 20 on val acc)
deeplob/evaluate.py     metrics + figures -> matrics/
deeplob/trading_sim.py  simple trading simulation (paper Sec. V-D) -> matrics/
data/                   FI-2010 NoAuction DecPre files (Setup 2: days 1-7 train, days 8-10 test)
checkpoints/            trained weights, training histories, test predictions
matrics/                all metrics, tables and graphs
logs/                   training logs
```

**Results and full write-up: [`REPORT.md`](REPORT.md).**

## Data (not included in this repository)
The FI-2010 files are too large for GitHub (72–579 MB each).
1. Download `data/data.zip` from the authors' repository:
   <https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books>
2. Unzip these files into `data/`:
   - `Train_Dst_NoAuction_DecPre_CF_7.txt`
   - `Test_Dst_NoAuction_DecPre_CF_7.txt`
   - `Test_Dst_NoAuction_DecPre_CF_8.txt`
   - `Test_Dst_NoAuction_DecPre_CF_9.txt`

FI-2010 is from Ntakaris et al. (2018) and is licensed CC BY 4.0.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # torch CUDA build: see https://pytorch.org
```

## Run (from the project root, with the venv)
```powershell
.\.venv\Scripts\python.exe -m deeplob.train --horizons 10 20 50     # GPU used automatically
.\.venv\Scripts\python.exe -m deeplob.evaluate --horizons 10 20 50
.\.venv\Scripts\python.exe -m deeplob.trading_sim --horizons 10 20 50
```
To use the Z-score FI-2010 files (paper text), put `Train/Test_Dst_NoAuction_ZScore_CF_*.txt` in `data/` and add
`--norm ZScore` to each command.

## Environment
Python 3.12, torch 2.11.0+cu128 (RTX 4060), numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2, scipy 1.18.1.
TensorFlow 2.22 / Keras 3.16 are also installed but are not used, because TF has no GPU support on native Windows.
