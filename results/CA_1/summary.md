# Results summary: store CA_1

## Decision rule (central experiment: M3 global vs M4 per-cluster)

- **criterion_a_all_origins**: True
- **criterion_b_ci_excludes_zero_in_a_cluster**: True
- **criterion_c_beats_label_control**: True
- **improvement_M4_over_M3**: 0.059338723966329554
- **improvement_M5_over_M3**: 0.013373044889172125
- **M5_significant_overall**: True
- **M4_significant_overall**: True
- **verdict**: SUPPORTED: per-cluster models beat the global model at every origin, significantly in at least one cluster, and by more than the cluster-label control.
- **rmse_M3**: 2.2112648023936377
- **rmse_M4**: 2.214371228863573
- **metric_note**: The decision rule uses MASE. Per-cluster models do not improve RMSE (2.2144 vs 2.2113), which is dominated by high-volume series.

## Where the gain comes from

- **per_cluster / 0**: n_series=1034, mean_gain=-0.0128, share_of_total_gain=-0.0912, significant_gain=False, significant_loss=True
- **per_cluster / 1**: n_series=1420, mean_gain=0.1119, share_of_total_gain=1.0912, significant_gain=True, significant_loss=False
- **most_intermittent_cluster**: 1
- **gain_concentrated_in_most_intermittent_cluster**: True
- **interpretation**: The gain is concentrated in cluster 1 (most intermittent); other clusters gain little or lose accuracy.

## Loss-function check (Tweedie)

- **gain_from_partitioning_squared_error**: 0.0593
- **gain_from_partitioning_tweedie**: 0.0032
- **share_of_gain_remaining_under_tweedie**: 0.0538
- **partitioning_significant_under_tweedie**: True
- **tweedie_global_vs_per_cluster_squared_error**: -0.0051
- **interpretation**: On MASE, a single global model with a Tweedie loss matches or beats the per-cluster squared-error models, and under Tweedie loss partitioning keeps only 5% of its squared-error gain. This suggests that much of the segmentation benefit can be obtained through the choice of loss function.

## Tuning check

- **gain_from_partitioning_tuned**: 0.0305
- **significant**: True

## Soft vs hard mixture of experts

- **criterion_a_all_origins**: False
- **criterion_b_ci_excludes_zero**: False
- **gain_uncertain_series**: -0.0074
- **verdict**: NOT SUPPORTED: soft gating does not reliably beat hard gating.

## Learned gate (stretch goal)

- **gain_over_soft_gate**: 0.0108
- **significant**: True

## Aggregate metrics (mean over the three origins)

| model | kind | mase | rmse | pinball_50 | pinball_90 |
|---|---|---|---|---|---|
| M1_seasonal_naive | point | 1.0505 | 2.7788 | 0.6896 |  |
| M2_ridge | point | 1.0008 | 2.3048 | 0.6118 |  |
| M3_global | point | 0.9857 | 2.2113 | 0.5962 |  |
| M4_per_cluster | point | 0.9264 | 2.2144 | 0.5899 |  |
| M5_global_cluster_label | point | 0.9724 | 2.2094 | 0.5942 |  |
| M6_per_department | point | 0.9455 | 2.2038 | 0.5924 |  |
| M3_tweedie | point | 0.9213 | 2.2187 | 0.5865 |  |
| M4_tweedie | point | 0.9181 | 2.2192 | 0.5851 |  |
| M3_tuned | point | 0.9547 | 2.2082 | 0.5918 |  |
| M4_tuned | point | 0.9242 | 2.2124 | 0.5889 |  |
| M3_q90 | q90 |  |  |  | 0.3503 |
| M4_q90 | q90 |  |  |  | 0.3455 |
| MoE_hard | point | 0.9555 | 2.2117 | 0.5912 |  |
| MoE_soft | point | 0.9633 | 2.2046 | 0.5925 |  |
| MoE_learned_gate | point | 0.9525 | 2.2648 | 0.5877 |  |

## Per-cluster MASE (k-means clusters, ordered by intermittency)

| model | 0 | 1 | all |
|---|---|---|---|
| M1_seasonal_naive | 0.9980 | 1.0887 | 1.0505 |
| M2_ridge | 0.8514 | 1.1096 | 1.0008 |
| M3_global | 0.8251 | 1.1027 | 0.9857 |
| M4_per_cluster | 0.8380 | 0.9908 | 0.9264 |
| M5_global_cluster_label | 0.8356 | 1.0719 | 0.9724 |
| M6_per_department | 0.8280 | 1.0311 | 0.9455 |
| M3_tweedie | 0.8263 | 0.9904 | 0.9213 |
| M4_tweedie | 0.8272 | 0.9842 | 0.9181 |
| M3_tuned | 0.8288 | 1.0464 | 0.9547 |
| M4_tuned | 0.8341 | 0.9899 | 0.9242 |
| MoE_hard | 0.8302 | 1.0467 | 0.9555 |
| MoE_soft | 0.8298 | 1.0605 | 0.9633 |
| MoE_learned_gate | 0.8231 | 1.0468 | 0.9525 |

## Per-cluster RMSE (k-means clusters, ordered by intermittency)

| model | 0 | 1 | all |
|---|---|---|---|
| M1_seasonal_naive | 3.9839 | 1.3354 | 2.7788 |
| M2_ridge | 3.3369 | 1.0355 | 2.3048 |
| M3_global | 3.2005 | 0.9957 | 2.2113 |
| M4_per_cluster | 3.2088 | 0.9879 | 2.2144 |
| M5_global_cluster_label | 3.1977 | 0.9947 | 2.2094 |
| M6_per_department | 3.1902 | 0.9910 | 2.2038 |
| M3_tweedie | 3.2152 | 0.9897 | 2.2187 |
| M4_tweedie | 3.2163 | 0.9886 | 2.2192 |
| M3_tuned | 3.1961 | 0.9939 | 2.2082 |
| M4_tuned | 3.2053 | 0.9887 | 2.2124 |
| MoE_hard | 3.2017 | 0.9946 | 2.2117 |
| MoE_soft | 3.1908 | 0.9930 | 2.2046 |
| MoE_learned_gate | 3.2900 | 0.9911 | 2.2648 |

## Per-department MASE

| model | FOODS_1 | FOODS_2 | FOODS_3 | HOUSEHOLD_1 | HOUSEHOLD_2 | all |
|---|---|---|---|---|---|---|
| M1_seasonal_naive | 1.0926 | 1.1373 | 1.0225 | 1.0398 | 1.0213 | 1.0505 |
| M2_ridge | 1.0120 | 1.0629 | 0.9691 | 0.9549 | 1.0455 | 1.0008 |
| M3_global | 0.9827 | 1.0329 | 0.8970 | 0.9494 | 1.1284 | 0.9857 |
| M4_per_cluster | 0.9262 | 0.9910 | 0.8801 | 0.9034 | 0.9736 | 0.9264 |
| M5_global_cluster_label | 0.9639 | 1.0149 | 0.8899 | 0.9322 | 1.1148 | 0.9724 |
| M6_per_department | 0.9927 | 0.9987 | 0.9145 | 0.9015 | 0.9785 | 0.9455 |
| M3_tweedie | 0.9203 | 0.9893 | 0.8778 | 0.8973 | 0.9627 | 0.9213 |
| M4_tweedie | 0.9175 | 0.9861 | 0.8721 | 0.8954 | 0.9621 | 0.9181 |
| M3_tuned | 0.9506 | 1.0106 | 0.8954 | 0.9231 | 1.0398 | 0.9547 |
| M4_tuned | 0.9239 | 0.9874 | 0.8783 | 0.9014 | 0.9719 | 0.9242 |
| MoE_hard | 0.9612 | 1.0169 | 0.8964 | 0.9296 | 1.0260 | 0.9555 |
| MoE_soft | 0.9603 | 1.0217 | 0.8991 | 0.9371 | 1.0482 | 0.9633 |
| MoE_learned_gate | 0.9431 | 1.0154 | 0.8889 | 0.9235 | 1.0387 | 0.9525 |

## Paired comparisons (overall rows; see tables/comparisons.csv for every cluster)

Errors are per-series MASE for point forecasts and 0.9-quantile pinball loss for the quantile models (M3_q90 vs M4_q90). Difference = error(B) - error(A); negative values favor B.

| A | B | n_series | mean_A | mean_B | mean_diff | ci_low | ci_high | wilcoxon_p | rank_biserial |
|---|---|---|---|---|---|---|---|---|---|
| M3_global | M4_per_cluster | 2454 | 0.9857 | 0.9264 | -0.0593 | -0.0680 | -0.0511 | <0.0001 | -0.3784 |
| M3_global | M5_global_cluster_label | 2454 | 0.9857 | 0.9724 | -0.0134 | -0.0157 | -0.0111 | <0.0001 | -0.3327 |
| M5_global_cluster_label | M4_per_cluster | 2454 | 0.9724 | 0.9264 | -0.0460 | -0.0532 | -0.0393 | <0.0001 | -0.3188 |
| M3_global | M6_per_department | 2454 | 0.9857 | 0.9455 | -0.0402 | -0.0481 | -0.0330 | <0.0001 | -0.2115 |
| M6_per_department | M4_per_cluster | 2454 | 0.9455 | 0.9264 | -0.0191 | -0.0240 | -0.0147 | <0.0001 | -0.1832 |
| M3_global | M3_tweedie | 2454 | 0.9857 | 0.9213 | -0.0645 | -0.0749 | -0.0552 | <0.0001 | -0.4289 |
| M4_per_cluster | M3_tweedie | 2454 | 0.9264 | 0.9213 | -0.0051 | -0.0085 | -0.0024 | <0.0001 | -0.1302 |
| M3_tweedie | M4_tweedie | 2454 | 0.9213 | 0.9181 | -0.0032 | -0.0047 | -0.0017 | <0.0001 | -0.0933 |
| M3_tuned | M4_tuned | 2454 | 0.9547 | 0.9242 | -0.0305 | -0.0359 | -0.0256 | <0.0001 | -0.2144 |
| M3_q90 | M4_q90 | 2454 | 0.3503 | 0.3455 | -0.0047 | -0.0069 | -0.0029 | <0.0001 | -0.0942 |
| M1_seasonal_naive | M3_global | 2454 | 1.0505 | 0.9857 | -0.0648 | -0.0800 | -0.0498 | <0.0001 | -0.3681 |
| M2_ridge | M3_global | 2454 | 1.0008 | 0.9857 | -0.0151 | -0.0217 | -0.0076 | <0.0001 | -0.4286 |
| MoE_hard | MoE_soft | 2454 | 0.9555 | 0.9633 | 0.0078 | 0.0062 | 0.0096 | <0.0001 | 0.2462 |
| MoE_soft | MoE_learned_gate | 2454 | 0.9633 | 0.9525 | -0.0108 | -0.0143 | -0.0076 | <0.0001 | -0.3528 |
| M4_per_cluster | MoE_soft | 2454 | 0.9264 | 0.9633 | 0.0369 | 0.0311 | 0.0441 | <0.0001 | 0.4216 |
