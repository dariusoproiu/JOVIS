# Phase 6 RGB-to-Methane U-Net Baseline

## Frozen test result

The selected checkpoint is epoch 6 from a 10-epoch CPU run. The test set contains 348 patches from the untouched perijoves 14, 24, 33, 34.

| Metric | U-Net | Constant train-mean baseline |
|---|---:|---:|
| All-valid-pixel MAE (RDR units) | 148.020 | 375.503 |
| All-valid-pixel RMSE (RDR units) | 223.613 | — |
| Vortex-ROI MAE (RDR units) | 209.638 | 377.129 |
| Overall MAE improvement | 60.58% | — |
| Vortex-ROI MAE improvement | 44.41% | — |

## Interpretation

This is the required simple baseline, not the proposed final architecture. It uses RGB only and predicts the observed 889-nm methane image. Evaluation is perijove-disjoint and performed once on the frozen test split. The comparison establishes whether image-aware learning improves over a non-spatial train-mean prediction; Phase 7 must compare the proposed model against this checkpoint under the identical split and masks.
