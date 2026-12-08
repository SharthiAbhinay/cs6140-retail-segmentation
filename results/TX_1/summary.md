# Results summary: store TX_1

## Decision rule (central experiment: M3 global vs M4 per-cluster)

- **criterion_a_all_origins**: True
- **criterion_b_ci_excludes_zero_in_a_cluster**: True
- **criterion_c_beats_label_control**: True
- **improvement_M4_over_M3**: 0.1149039289433067
- **improvement_M5_over_M3**: 0.007936095273292754
- **M5_significant_overall**: True
- **M4_significant_overall**: True
- **verdict**: SUPPORTED: per-cluster models beat the global model at every origin, significantly in at least one cluster, and by more than the cluster-label control.
- **rmse_M3**: 1.9384544794063663
- **rmse_M4**: 1.9420531607339395
- **metric_note**: The decision rule uses MASE. Per-cluster models do not improve RMSE (1.9421 vs 1.9385), which is dominated by high-volume series.

## Where the gain comes from

- **per_cluster / 0**: n_series=974, mean_gain=-0.0232, share_of_total_gain=-0.0798, significant_gain=False, significant_loss=True
- **per_cluster / 1**: n_series=1487, mean_gain=0.2053, share_of_total_gain=1.0798, significant_gain=True, significant_loss=False
- **most_intermittent_cluster**: 1
- **gain_concentrated_in_most_intermittent_cluster**: True
- **interpretation**: The gain is concentrated in cluster 1 (most intermittent); other clusters gain little or lose accuracy.

## Loss-function check (Tweedie)

- **gain_from_partitioning_squared_error**: 0.1149
- **gain_from_partitioning_tweedie**: -0.0000
- **share_of_gain_remaining_under_tweedie**: -0.0001
- **partitioning_significant_under_tweedie**: False
- **tweedie_global_vs_per_cluster_squared_error**: -0.0060
- **interpretation**: On MASE, a single global model with a Tweedie loss matches or beats the per-cluster squared-error models, and under Tweedie loss partitioning keeps none of its squared-error gain. This suggests that much of the segmentation benefit can be obtained through the choice of loss function.

## Tuning check

- **gain_from_partitioning_tuned**: 0.0816
- **significant**: True

## Soft vs hard mixture of experts

- **criterion_a_all_origins**: False
- **criterion_b_ci_excludes_zero**: False
- **gain_uncertain_series**: -0.0407
- **verdict**: NOT SUPPORTED: soft gating does not reliably beat hard gating.

## Learned gate (stretch goal)

- **gain_over_soft_gate**: 0.0559
- **significant**: True

## Aggregate metrics (mean over the three origins)

| model | kind | mase | rmse | pinball_50 | pinball_90 |
|---|---|---|---|---|---|
| M1_seasonal_naive | point | 1.2224 | 2.3747 | 0.5391 |  |
| M2_ridge | point | 1.2771 | 1.9286 | 0.4921 |  |
| M3_global | point | 1.2525 | 1.9385 | 0.4837 |  |
| M4_per_cluster | point | 1.1376 | 1.9421 | 0.4770 |  |
| M5_global_cluster_label | point | 1.2446 | 1.9397 | 0.4834 |  |
| M6_per_department | point | 1.2298 | 1.9541 | 0.4857 |  |
| M3_tweedie | point | 1.1317 | 1.8919 | 0.4707 |  |
| M4_tweedie | point | 1.1317 | 1.8986 | 0.4709 |  |
| M3_tuned | point | 1.2149 | 1.9299 | 0.4826 |  |
| M4_tuned | point | 1.1333 | 1.9355 | 0.4769 |  |
| M3_q90 | q90 |  |  |  | 0.2903 |
| M4_q90 | q90 |  |  |  | 0.2875 |
| MoE_hard | point | 1.1748 | 1.9127 | 0.4787 |  |
| MoE_soft | point | 1.2027 | 1.9087 | 0.4808 |  |
| MoE_learned_gate | point | 1.1468 | 2.0108 | 0.4694 |  |

## Per-cluster MASE (k-means clusters, ordered by intermittency)

| model | 0 | 1 | all |
|---|---|---|---|
| M1_seasonal_naive | 0.9636 | 1.3918 | 1.2224 |
| M2_ridge | 0.8267 | 1.5721 | 1.2771 |
| M3_global | 0.8093 | 1.5429 | 1.2525 |
| M4_per_cluster | 0.8324 | 1.3375 | 1.1376 |
| M5_global_cluster_label | 0.8245 | 1.5197 | 1.2446 |
| M6_per_department | 0.8185 | 1.4992 | 1.2298 |
| M3_tweedie | 0.8112 | 1.3416 | 1.1317 |
| M4_tweedie | 0.8160 | 1.3384 | 1.1317 |
| M3_tuned | 0.8129 | 1.4782 | 1.2149 |
| M4_tuned | 0.8260 | 1.3346 | 1.1333 |
| MoE_hard | 0.8206 | 1.4068 | 1.1748 |
| MoE_soft | 0.8201 | 1.4534 | 1.2027 |
| MoE_learned_gate | 0.8040 | 1.3713 | 1.1468 |

## Per-cluster RMSE (k-means clusters, ordered by intermittency)

| model | 0 | 1 | all |
|---|---|---|---|
| M1_seasonal_naive | 3.5498 | 1.0386 | 2.3747 |
| M2_ridge | 2.8950 | 0.8164 | 1.9286 |
| M3_global | 2.9238 | 0.7869 | 1.9385 |
| M4_per_cluster | 2.9330 | 0.7790 | 1.9421 |
| M5_global_cluster_label | 2.9263 | 0.7858 | 1.9397 |
| M6_per_department | 2.9502 | 0.7866 | 1.9541 |
| M3_tweedie | 2.8486 | 0.7802 | 1.8919 |
| M4_tweedie | 2.8595 | 0.7810 | 1.8986 |
| M3_tuned | 2.9112 | 0.7827 | 1.9299 |
| M4_tuned | 2.9216 | 0.7802 | 1.9355 |
| MoE_hard | 2.8805 | 0.7874 | 1.9127 |
| MoE_soft | 2.8752 | 0.7837 | 1.9087 |
| MoE_learned_gate | 3.0450 | 0.7861 | 2.0108 |

## Per-department MASE

| model | FOODS_1 | FOODS_2 | FOODS_3 | HOUSEHOLD_1 | HOUSEHOLD_2 | all |
|---|---|---|---|---|---|---|
| M1_seasonal_naive | 1.1025 | 1.0026 | 0.9794 | 1.7896 | 1.2472 | 1.2224 |
| M2_ridge | 1.0917 | 1.0171 | 1.0952 | 1.7972 | 1.3114 | 1.2771 |
| M3_global | 1.0766 | 1.0160 | 0.9738 | 1.7452 | 1.4478 | 1.2525 |
| M4_per_cluster | 1.0117 | 0.9379 | 0.9143 | 1.6524 | 1.1723 | 1.1376 |
| M5_global_cluster_label | 1.0568 | 0.9924 | 0.9560 | 1.7396 | 1.4703 | 1.2446 |
| M6_per_department | 1.1681 | 0.9334 | 1.0170 | 1.8812 | 1.1543 | 1.2298 |
| M3_tweedie | 1.0056 | 0.9353 | 0.9071 | 1.6603 | 1.1516 | 1.1317 |
| M4_tweedie | 1.0016 | 0.9359 | 0.9058 | 1.6489 | 1.1665 | 1.1317 |
| M3_tuned | 1.0632 | 0.9998 | 0.9584 | 1.6647 | 1.3921 | 1.2149 |
| M4_tuned | 1.0073 | 0.9355 | 0.9108 | 1.6451 | 1.1682 | 1.1333 |
| MoE_hard | 1.0431 | 0.9751 | 0.9472 | 1.6710 | 1.2376 | 1.1748 |
| MoE_soft | 1.0542 | 0.9919 | 0.9618 | 1.6839 | 1.3180 | 1.2027 |
| MoE_learned_gate | 0.9978 | 0.9389 | 0.9120 | 1.6453 | 1.2324 | 1.1468 |

## Paired comparisons (overall rows; see tables/comparisons.csv for every cluster)

Errors are per-series MASE for point forecasts and 0.9-quantile pinball loss for the quantile models (M3_q90 vs M4_q90). Difference = error(B) - error(A); negative values favor B.

| A | B | n_series | mean_A | mean_B | mean_diff | ci_low | ci_high | wilcoxon_p | rank_biserial |
|---|---|---|---|---|---|---|---|---|---|
| M3_global | M4_per_cluster | 2461 | 1.2525 | 1.1376 | -0.1149 | -0.1380 | -0.0974 | <0.0001 | -0.4540 |
| M3_global | M5_global_cluster_label | 2461 | 1.2525 | 1.2446 | -0.0079 | -0.0115 | -0.0028 | <0.0001 | -0.1902 |
| M5_global_cluster_label | M4_per_cluster | 2461 | 1.2446 | 1.1376 | -0.1070 | -0.1338 | -0.0888 | <0.0001 | -0.3988 |
| M3_global | M6_per_department | 2461 | 1.2525 | 1.2298 | -0.0227 | -0.0523 | 0.0271 | 0.0234 | 0.0528 |
| M6_per_department | M4_per_cluster | 2461 | 1.2298 | 1.1376 | -0.0922 | -0.1567 | -0.0553 | <0.0001 | -0.2402 |
| M3_global | M3_tweedie | 2461 | 1.2525 | 1.1317 | -0.1209 | -0.1414 | -0.1050 | <0.0001 | -0.5384 |
| M4_per_cluster | M3_tweedie | 2461 | 1.1376 | 1.1317 | -0.0060 | -0.0100 | -0.0014 | <0.0001 | -0.0965 |
| M3_tweedie | M4_tweedie | 2461 | 1.1317 | 1.1317 | 0.0000 | -0.0040 | 0.0035 | 0.1790 | 0.0313 |
| M3_tuned | M4_tuned | 2461 | 1.2149 | 1.1333 | -0.0816 | -0.0938 | -0.0665 | <0.0001 | -0.4224 |
| M3_q90 | M4_q90 | 2461 | 0.2903 | 0.2875 | -0.0028 | -0.0046 | -0.0009 | 0.0001 | -0.0886 |
| M1_seasonal_naive | M3_global | 2461 | 1.2224 | 1.2525 | 0.0302 | 0.0117 | 0.0498 | 0.0004 | -0.0828 |
| M2_ridge | M3_global | 2461 | 1.2771 | 1.2525 | -0.0246 | -0.0331 | -0.0155 | <0.0001 | -0.3969 |
| MoE_hard | MoE_soft | 2461 | 1.1748 | 1.2027 | 0.0279 | 0.0243 | 0.0319 | <0.0001 | 0.2453 |
| MoE_soft | MoE_learned_gate | 2461 | 1.2027 | 1.1468 | -0.0559 | -0.0600 | -0.0519 | <0.0001 | -0.7470 |
| M4_per_cluster | MoE_soft | 2461 | 1.1376 | 1.2027 | 0.0651 | 0.0582 | 0.0719 | <0.0001 | 0.5051 |
