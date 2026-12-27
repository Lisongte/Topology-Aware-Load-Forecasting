# Topology-Aware Load Forecasting

This project estimates which branch and phase supply each customer, then forecasts the current on each branch phase for the next 24 hours. Readings are spaced 15 minutes apart, so each forecast contains 96 values in amperes.

## Data availability

**The original meter readings belong to a company and are not publicly available for download.** This repository contains the implementation only. Running the experiments requires authorized access to a compatible local dataset.

原始电表数据为企业内部数据，不对外公开，无法下载。本仓库仅提供代码，运行实验需自行准备有权使用且格式兼容的数据。

## Method

The topology estimator compares voltage traces within the same transformer area. It searches over time offsets and phase assignments, then selects the branch with the highest Pearson correlation score. Agreement across two time periods measures the stability of these assignments.

The forecaster groups customers by branch and phase. For each time step it computes the sum and maximum of their current magnitudes. An LSTM, GRU or Transformer uses seven days of history to predict a correction to the mean daily profile. The experiments compare inferred groups, shuffled groups, branch history alone and combined inputs.

## Run

Install the dependencies and specify a local CSV file.

```bash
python -m pip install -r requirements.txt
python forecast.py --csv /path/to/meters.csv
```

The reader expects a GBK-encoded CSV with one row per meter channel. The first column identifies the transformer area. The other columns are `表ID`, `表类别` (用户表 or 导轨表), `通道`, and consecutive readings `t_0`, `t_1`, … at 15-minute intervals. Single-phase meters use `ua` and `ia`. Three-phase meters also provide `ub`, `uc`, `ib` and `ic`.

The default input path is `data/meters.csv`. Local outputs under `study/` include inferred connections, checkpoints, predictions, error metrics and a comparison plot. Keep these files private because they can contain meter identifiers and readings.

## Source files

| File | Purpose |
| --- | --- |
| `topology.py` | Read meter data and infer branch, phase and time offset |
| `forecast.py` | Aggregate current features, train models and run comparisons |
| `controls.py` | Evaluate seven-day mean and linear regression baselines |
| `report.py` | Summarize MAE and RMSE and plot predictions |
| `verify.py` | Check the original 77-day protocol using the default paths and seeds 42, 43 and 44 |
