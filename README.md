# Does Data-Driven Segmentation Improve Retail Demand Forecasting?

CS6140 mini project — Sharthi Abhinay.

This code implements every stage of the proposal: it clusters Walmart (M5) product series by their sales behavior, then tests whether one LightGBM model per cluster forecasts better than one global model. It also runs the control models, the Tweedie and tuning checks, the mixture of experts (soft, hard, and learned gates), the second-store replication, the statistical tests, and the learning-curve fallback.

**Main findings** (mean MASE over three rolling 28-day test windows; lower is better):

| Model | CA_1 | TX_1 |
|---|---|---|
| M1 Seasonal naive | 1.051 | 1.222 |
| M3 Global LightGBM (squared error) | 0.986 | 1.253 |
| M4 Per-cluster LightGBM (squared error) | 0.926 | 1.138 |
| M5 Global LightGBM + cluster label | 0.972 | 1.245 |
| M3 Global LightGBM (Tweedie) | 0.921 | 1.132 |
| M4 Per-cluster LightGBM (Tweedie) | 0.918 | 1.132 |

- Per-cluster models reduced MASE by 6.0% (CA_1) and 9.2% (TX_1) relative to the global squared-error model, with the whole gain in the intermittent cluster, so the proposal's MASE-based hypothesis is supported in both stores. RMSE did not improve.
- A single global model with a Tweedie loss matched or beat the per-cluster models on MASE, and under the Tweedie loss partitioning added at most 0.003 MASE: much of the segmentation benefit can be obtained by changing the loss function.
- Soft mixture-of-experts gating did not beat hard gating.

The full report is in `report/`, and every number above comes from `results/`.

## 1. Setup

The results were produced with Python 3.14.0 on Windows, using the exact library versions pinned in `requirements.txt`. You need about 8 GB of RAM.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (on macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**What this repository contains:** the code, configuration, tests, and the final results for both stores (`results/`: saved predictions, metric tables, statistical comparisons, figures, and logs). **It does not contain** the M5 data, raw or processed, which must be downloaded from Kaggle (section 2), or any Python environment.

## 2. Get the data

1. Sign in to Kaggle, open https://www.kaggle.com/competitions/m5-forecasting-accuracy/data, and accept the competition rules.
2. Download the data and copy these three files into `data/raw/`:
   - `sales_train_evaluation.csv`
   - `calendar.csv`
   - `sell_prices.csv`

## 3. Check the installation (no Kaggle data needed)

```bash
python tests/test_pipeline.py
python tools/make_synthetic_m5.py
python run.py --config config_synthetic.yaml --fast
```

The tests check leakage control, the splits, the baselines, the metrics, and the statistics. The synthetic run builds a small fake dataset in M5 format and runs the whole pipeline on it; its numbers mean nothing.

To confirm that the pinned versions install cleanly, create a brand-new environment and run the tests in it:

```bash
python -m venv fresh_env
fresh_env\Scripts\activate
pip install -r requirements.txt
python tests/test_pipeline.py
```

## 4. Run the project

```bash
python run.py --store CA_1                            # primary store: all stages + evaluation
python run.py --store TX_1                            # Stage F: replication store
python compare_stores.py                              # Stage F: compare the two stores
python run.py --store CA_1 --stages learning_curve    # fallback analysis (Section 3.4)
```

Stages: `prepare`, `segment`, `eda`, `core`, `controls`, `moe`, `evaluate` (all run by default), plus `learning_curve`. Run a subset with `--stages`, e.g. `--stages evaluate` to rebuild the tables from the predictions that exist so far.

**Resuming:** each model's predictions are saved as soon as it finishes. If a run stops (for example, the laptop sleeps), run the same command again; finished models are skipped.

**Recomputing:** `--redo M2_ridge` recomputes only the named models (comma-separated). `--force` recomputes everything. If you recompute the segmentation, also recompute every model, because they depend on the clusters.

**Changing settings:** because finished models are skipped, editing `config.yaml` and rerunning does *not* retrain models that already have predictions. Each model's log records a fingerprint of the settings it was trained with, and the run prints a warning when saved predictions were made with different settings than the current config. Use `--redo` or `--force` to retrain them.

**Runtime:** on CA_1 most models take 1–3 minutes. The tuning experiments (M3_tuned, M4_tuned) are the slowest part. Keep the laptop awake while it runs.

### Reproducing the results

There are two levels of reproduction:

- **Re-evaluate the saved predictions** (a few minutes, no retraining). This uses the predictions in `results/` together with the processed data. The submission zip includes `data/processed/`, so `--stages evaluate` is enough there. In a fresh clone of this repository, first download the Kaggle files into `data/raw/`, then add the `prepare` stage, which rebuilds `data/processed/` without retraining any model:
  ```bash
  python run.py --store CA_1 --stages prepare,evaluate
  python run.py --store TX_1 --stages prepare,evaluate
  python compare_stores.py
  ```
- **Retrain everything from the raw data** (a few hours). This needs the Kaggle files in `data/raw/`:
  ```bash
  python run.py --store CA_1 --force
  python run.py --store TX_1 --force
  python compare_stores.py
  python run.py --store CA_1 --stages learning_curve
  ```

## 5. Outputs

Everything for a store is in `results/<store>/`. Start with `summary.md`.

| File | Contents |
|---|---|
| `summary.md` | Decision-rule verdict, where the gain comes from, loss-function and tuning checks, mixture-of-experts results, all metric tables |
| `tables/aggregate_metrics.csv` | RMSE, MASE, pinball loss per model and origin |
| `tables/per_cluster_metrics.csv`, `per_department_metrics.csv` | The same metrics per k-means cluster and per department |
| `tables/comparisons.csv` | Paired tests: mean difference, bootstrap CI, Wilcoxon p, Holm-adjusted p, rank-biserial effect size |
| `tables/decision.json` | The decision rule and the extra checks, machine-readable |
| `tables/data_description.csv` | Data description by department |
| `tables/latex/*.tex` | The main tables in LaTeX, ready for the report |
| `segmentation/` | Features, PCA loadings, cluster assignments, profiles, model-selection scores |
| `figures/` | All figures |
| `logs/` | Settings, selected hyperparameters, and run times for every model |

`results/replication/` holds the CA_1 vs TX_1 comparison from `compare_stores.py`.

## 6. How the code maps to the proposal

| Proposal | Code |
|---|---|
| 3.1 Data: CA_1, FOODS + HOUSEHOLD, trimming, ≥365 days, splits | `src/data.py`, `src/fc_features.py` |
| Stage A: six segmentation features (before day 1,830) | `src/seg_features.py` |
| Stage B: PCA, k-means + silhouette, Ward + ARI, GMM + BIC, profiles | `src/segmentation.py`, `src/eda.py` |
| Stage C: M1 seasonal naive, M2 ridge (+ Durbin–Watson, Breusch–Pagan), M3 global, M4 per-cluster | `src/experiments.py` (`run_core`), `src/models.py` |
| Stage D: M5 cluster label, M6 per-department, Tweedie, tuning, quantile 0.9 | `run_controls` |
| Stage E: soft vs hard mixture of experts; learned gate (stretch goal) | `run_moe` |
| Stage F: replication | `python run.py --store TX_1`, `compare_stores.py` |
| 3.3 Metrics, Wilcoxon, bootstrap CI, Holm, effect sizes, decision rule | `src/evaluate.py`, `src/stats_tests.py` |
| 3.4 Fallback learning curves | `src/learning_curve.py` |
| Final report | `report/report.tex` |
| Submission zip | `tools/package_submission.py` |

## 7. Beyond the decision rule

The proposal's decision rule compares M3 and M4 under a squared-error loss. `summary.md` also reports three checks that explain *why* any gain happens:

- **Where the gain comes from:** each cluster's share of the improvement, and whether it is concentrated in the most intermittent cluster (the second half of the hypothesis).
- **Loss-function check:** how much of the per-cluster gain remains when both models use a Tweedie loss, and whether a Tweedie global model already matches the per-cluster models.
- **Tuning check:** whether the per-cluster gain survives when both sides are tuned.

## 8. Implementation choices

These details are not spelled out in the proposal, and the report describes them:

- **Trend feature** is the OLS slope × 365 divided by the series mean (relative change per year), winsorized at the 1st/99th percentile. `cv` and `mean_weekly_volume` are log-transformed.
- **Seasonal strength** uses F_S = max(0, 1 − Var(remainder) / Var(seasonal + remainder)) from STL with period 7.
- **Clusters are numbered by intermittency** (cluster 0 is the least intermittent), for both k-means and the GMM.
- **GMM size constraint:** K is chosen by BIC among the values of K whose components each hold at least 100 series (by most probable component), so every mixture-of-experts expert has enough training data.
- **Early stopping and refitting:** each LightGBM model is early-stopped on the 28-day validation window, then refit on training + validation data with that number of trees before forecasting the test window.
- **Tuning and the Tweedie power** are selected on the earliest origin's validation window only, then reused at all three origins. One Tweedie power is chosen for all clusters in M4.
- **Mixture-of-experts experts** do not use the product ID, so each expert can forecast products outside its own GMM component. All three gates use the same experts, so their comparisons isolate the gating rule.
- **Learned gate:** a multinomial logistic regression on the standardized segmentation features, trained at each origin to predict which expert had the lowest validation-window MASE for each series. Its probabilities blend the experts' test forecasts. It is trained *after* the experts, not jointly with them as in a classic mixture of experts. It uses no test-window data, but the experts were early-stopped on the same validation window, so the labels slightly favor each series' own expert.
- **Ridge diagnostics:** Durbin–Watson per series and a Breusch–Pagan test (squared residuals regressed on fitted values) on a random sample of 300 series' training residuals.
- **MASE scale** is the in-sample error of the seasonal naive method (lag 7) on all days before the test window, including the validation window (the models are refit on it). Series with a zero scale are excluded from MASE averages.
- **Prices** for the forecast window are treated as known at the forecast origin, as in the M5 competition.
- **Paired tests** use each series' MASE averaged over the three origins. Differences are error(B) − error(A), so negative values favor B. The bootstrap resamples series as if they were independent, although series in the same store can be correlated.
- **Learning curves** were run for CA_1 only, at the final origin.
- **All forecasts are clipped at zero.**

## 9. Final report

`report/` holds the final report as submitted (PDF) and its LaTeX source.

## 10. Reproducibility

All randomness uses `seed: 42` from `config.yaml`. The exact settings of each run are saved in `results/<store>/logs/config_used.json`, and each model's selected settings, training time, and settings fingerprint are in `results/<store>/logs/<model>.json`.

## 11. Submission package

```bash
python tools/package_submission.py
```

This writes `Sharthi_Abhinay_CS6140_MiniProject.zip` next to the project folder, with a top-level folder named `Machine_Learning_Project`. It includes the code, configs, tests, README, processed data, results for both stores and the replication, and the report. It leaves out the Python environment, git history, caches, the raw Kaggle files (which can be downloaded again), and synthetic or fast-mode outputs. Use `--name` to choose a different file name.
