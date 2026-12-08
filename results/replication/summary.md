# Replication: CA_1 vs TX_1

## Central verdict per store

- **CA_1**: SUPPORTED: per-cluster models beat the global model at every origin, significantly in at least one cluster, and by more than the cluster-label control.
- **TX_1**: SUPPORTED: per-cluster models beat the global model at every origin, significantly in at least one cluster, and by more than the cluster-label control.

## Where the gain comes from

- **CA_1**: The gain is concentrated in cluster 1 (most intermittent); other clusters gain little or lose accuracy.
- **TX_1**: The gain is concentrated in cluster 1 (most intermittent); other clusters gain little or lose accuracy.

## Loss-function check

- **CA_1**: On MASE, a single global model with a Tweedie loss matches or beats the per-cluster squared-error models, and under Tweedie loss partitioning keeps only 5% of its squared-error gain. This suggests that much of the segmentation benefit can be obtained through the choice of loss function.
- **TX_1**: On MASE, a single global model with a Tweedie loss matches or beats the per-cluster squared-error models, and under Tweedie loss partitioning keeps none of its squared-error gain. This suggests that much of the segmentation benefit can be obtained through the choice of loss function.

## Key comparisons (9 of 10 replicate)

A comparison replicates when it has the same direction and significance in every store.

| A | B | CA_1_mean_diff | CA_1_ci | CA_1_result | TX_1_mean_diff | TX_1_ci | TX_1_result | replicates |
|---|---|---|---|---|---|---|---|---|
| M3_global | M4_per_cluster | -0.0593 | [-0.0680, -0.0511] | B better (significant) | -0.1149 | [-0.1380, -0.0974] | B better (significant) | True |
| M3_global | M5_global_cluster_label | -0.0134 | [-0.0157, -0.0111] | B better (significant) | -0.0079 | [-0.0115, -0.0028] | B better (significant) | True |
| M5_global_cluster_label | M4_per_cluster | -0.0460 | [-0.0532, -0.0393] | B better (significant) | -0.1070 | [-0.1338, -0.0888] | B better (significant) | True |
| M6_per_department | M4_per_cluster | -0.0191 | [-0.0240, -0.0147] | B better (significant) | -0.0922 | [-0.1567, -0.0553] | B better (significant) | True |
| M3_global | M3_tweedie | -0.0645 | [-0.0749, -0.0552] | B better (significant) | -0.1209 | [-0.1414, -0.1050] | B better (significant) | True |
| M3_tweedie | M4_tweedie | -0.0032 | [-0.0047, -0.0017] | B better (significant) | 0.0000 | [-0.0040, 0.0035] | no significant difference | False |
| M3_tuned | M4_tuned | -0.0305 | [-0.0359, -0.0256] | B better (significant) | -0.0816 | [-0.0938, -0.0665] | B better (significant) | True |
| M3_q90 | M4_q90 | -0.0047 | [-0.0069, -0.0029] | B better (significant) | -0.0028 | [-0.0046, -0.0009] | B better (significant) | True |
| MoE_hard | MoE_soft | 0.0078 | [0.0062, 0.0096] | B worse (significant) | 0.0279 | [0.0243, 0.0319] | B worse (significant) | True |
| MoE_soft | MoE_learned_gate | -0.0108 | [-0.0143, -0.0076] | B better (significant) | -0.0559 | [-0.0600, -0.0519] | B better (significant) | True |

## Metrics side by side

| model | CA_1_mase | CA_1_rmse | TX_1_mase | TX_1_rmse | CA_1_pinball_90 | TX_1_pinball_90 | CA_1_rank | TX_1_rank |
|---|---|---|---|---|---|---|---|---|
| M1_seasonal_naive | 1.0505 | 2.7788 | 1.2224 | 2.3747 |  |  | 13 | 9 |
| M2_ridge | 1.0008 | 2.3048 | 1.2771 | 1.9286 |  |  | 12 | 13 |
| M3_global | 0.9857 | 2.2113 | 1.2525 | 1.9385 |  |  | 11 | 12 |
| M4_per_cluster | 0.9264 | 2.2144 | 1.1376 | 1.9421 |  |  | 4 | 4 |
| M5_global_cluster_label | 0.9724 | 2.2094 | 1.2446 | 1.9397 |  |  | 10 | 11 |
| M6_per_department | 0.9455 | 2.2038 | 1.2298 | 1.9541 |  |  | 5 | 10 |
| M3_tweedie | 0.9213 | 2.2187 | 1.1317 | 1.8919 |  |  | 2 | 1 |
| M4_tweedie | 0.9181 | 2.2192 | 1.1317 | 1.8986 |  |  | 1 | 2 |
| M3_tuned | 0.9547 | 2.2082 | 1.2149 | 1.9299 |  |  | 7 | 8 |
| M4_tuned | 0.9242 | 2.2124 | 1.1333 | 1.9355 |  |  | 3 | 3 |
| M3_q90 |  |  |  |  | 0.3503 | 0.2903 |  |  |
| M4_q90 |  |  |  |  | 0.3455 | 0.2875 |  |  |
| MoE_hard | 0.9555 | 2.2117 | 1.1748 | 1.9127 |  |  | 8 | 6 |
| MoE_soft | 0.9633 | 2.2046 | 1.2027 | 1.9087 |  |  | 9 | 7 |
| MoE_learned_gate | 0.9525 | 2.2648 | 1.1468 | 2.0108 |  |  | 6 | 5 |
