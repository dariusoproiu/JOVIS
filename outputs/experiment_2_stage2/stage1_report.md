# JOVIS Experiment 2 · Stage 1

## Matched detector results

Metrics are proportions except FP/window. Mean ± sample SD across three seeds. CV pools the out-of-fold predictions within each seed. Δ is paired against A, with a 95% percentile bootstrap over paired flybys and seed slots.

### Fixed warm start

| Variant | AP@50 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|
| A | 0.333 ± 0.015 | 0.110 ± 0.015 | 0.320 ± 0.174 | 0.528 ± 0.048 | 0.259 ± 0.185 | 0.211 ± 0.171 |
| B | 0.323 ± 0.060 <br>Δ -0.011 [-0.050, +0.042] | 0.099 ± 0.009 <br>Δ -0.011 [-0.022, -0.001] | 0.288 ± 0.062 <br>Δ -0.031 [-0.228, +0.134] | 0.568 ± 0.107 <br>Δ +0.040 [-0.048, +0.188] | 0.198 ± 0.057 <br>Δ -0.062 [-0.296, +0.111] | 0.144 ± 0.069 <br>Δ -0.067 [-0.333, +0.133] |
| C | 0.343 ± 0.025 <br>Δ +0.009 [-0.007, +0.056] | 0.108 ± 0.014 <br>Δ -0.002 [-0.007, +0.016] | 0.362 ± 0.094 <br>Δ +0.043 [-0.061, +0.171] | 0.502 ± 0.042 <br>Δ -0.025 [-0.083, +0.000] | 0.296 ± 0.128 <br>Δ +0.037 [-0.051, +0.148] | 0.267 ± 0.120 <br>Δ +0.056 [+0.000, +0.167] |

| Test flyby | Windows | Vortices | A AP@50 | B AP@50 | C AP@50 |
|---|---:|---:|---:|---:|---:|
| PJ33 | 15 | 13 | 0.336 ± 0.082 | 0.325 ± 0.092 <br>Δ -0.011 [-0.056, +0.022] | 0.340 ± 0.077 <br>Δ +0.004 [-0.011, +0.022] |
| PJ34 | 15 | 14 | 0.359 ± 0.103 | 0.362 ± 0.093 <br>Δ +0.003 [-0.050, +0.067] | 0.390 ± 0.066 <br>Δ +0.031 [-0.009, +0.067] |

### Grouped CV from scratch

| Variant | AP@50 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|
| A | 0.044 ± 0.023 | 0.010 ± 0.005 | 0.150 ± 0.036 | 0.159 ± 0.028 | 0.144 ± 0.045 | 0.667 ± 0.108 |
| B | 0.033 ± 0.023 <br>Δ -0.011 [-0.028, +0.003] | 0.010 ± 0.006 <br>Δ -0.001 [-0.005, +0.007] | 0.120 ± 0.029 <br>Δ -0.030 [-0.074, +0.014] | 0.138 ± 0.030 <br>Δ -0.021 [-0.074, +0.032] | 0.106 ± 0.029 <br>Δ -0.037 [-0.091, +0.011] | 0.588 ± 0.050 <br>Δ -0.078 [-0.333, +0.113] |
| C | 0.035 ± 0.016 <br>Δ -0.009 [-0.041, +0.029] | 0.008 ± 0.001 <br>Δ -0.003 [-0.016, +0.009] | 0.128 ± 0.028 <br>Δ -0.022 [-0.069, +0.049] | 0.139 ± 0.017 <br>Δ -0.020 [-0.075, +0.056] | 0.120 ± 0.035 <br>Δ -0.023 [-0.074, +0.047] | 0.650 ± 0.105 <br>Δ -0.016 [-0.179, +0.183] |

| Test flyby | Windows | Vortices | A AP@50 | B AP@50 | C AP@50 |
|---|---:|---:|---:|---:|---:|
| PJ27 | 13 | 10 | 0.022 ± 0.037 | 0.031 ± 0.033 <br>Δ +0.009 [+0.000, +0.027] | 0.102 ± 0.137 <br>Δ +0.080 [-0.016, +0.257] |
| PJ28 | 5 | 5 | 0.035 ± 0.060 | 0.000 ± 0.000 <br>Δ -0.035 [-0.104, +0.000] | 0.035 ± 0.060 <br>Δ +0.000 [+0.000, +0.000] |
| PJ29 | 7 | 8 | 0.087 ± 0.050 | 0.079 ± 0.069 <br>Δ -0.009 [-0.032, +0.006] | 0.060 ± 0.059 <br>Δ -0.027 [-0.075, +0.000] |
| PJ30 | 3 | 2 | 0.252 ± 0.252 | 0.252 ± 0.252 <br>Δ +0.000 [+0.000, +0.000] | 0.337 ± 0.292 <br>Δ +0.084 [+0.000, +0.252] |
| PJ31 | 8 | 6 | 0.000 ± 0.000 | 0.000 ± 0.000 <br>Δ +0.000 [+0.000, +0.000] | 0.009 ± 0.016 <br>Δ +0.009 [+0.000, +0.028] |
| PJ32 | 8 | 7 | 0.074 ± 0.074 | 0.050 ± 0.086 <br>Δ -0.025 [-0.074, +0.000] | 0.050 ± 0.086 <br>Δ -0.025 [-0.074, +0.000] |
| PJ33 | 15 | 13 | 0.075 ± 0.040 | 0.033 ± 0.030 <br>Δ -0.042 [-0.053, -0.034] | 0.056 ± 0.020 <br>Δ -0.019 [-0.050, +0.000] |
| PJ34 | 15 | 14 | 0.132 ± 0.117 | 0.120 ± 0.104 <br>Δ -0.012 [-0.041, +0.005] | 0.070 ± 0.065 <br>Δ -0.062 [-0.096, +0.000] |
| PJ36 | 7 | 7 | 0.139 ± 0.027 | 0.169 ± 0.018 <br>Δ +0.030 [+0.000, +0.070] | 0.150 ± 0.037 <br>Δ +0.011 [-0.045, +0.079] |

Per-flyby intervals resample paired seed slots only. The fixed split has two flybys, so its intervals are sensitive to flyby composition.

## Stratified recall

Strata use one-to-one AP@50 matching at the locked validation confidence cut. Coverage is measured inside the annotation ellipse and used only for evaluation. Methane brightness is the signed median difference between valid core and local ring pixels. Low RGB contrast uses the fold-training median absolute RGB core–ring difference. Size groups use fold-training ellipse-area tertiles. The <30% and 30–70% coverage groups contain zero test vortices in both tracks, so recall is undefined in those groups.

| Track | Dimension | Group | Objects | A recall | B recall | C recall |
|---|---|---|---:|---:|---:|---:|
| Fixed warm start | contrast | Bright CH4 | 7 | 0.095 ± 0.165 | 0.048 ± 0.082 | 0.095 ± 0.165 |
| Fixed warm start | contrast | Dark CH4 | 9 | 0.296 ± 0.280 | 0.185 ± 0.170 | 0.370 ± 0.170 |
| Fixed warm start | contrast | Low RGB contrast | 11 | 0.333 ± 0.139 | 0.303 ± 0.052 | 0.364 ± 0.091 |
| Fixed warm start | coverage | >70% | 27 | 0.259 ± 0.185 | 0.198 ± 0.057 | 0.296 ± 0.128 |
| Fixed warm start | size | Large | 13 | 0.179 ± 0.118 | 0.103 ± 0.044 | 0.205 ± 0.089 |
| Fixed warm start | size | Medium | 9 | 0.296 ± 0.170 | 0.222 ± 0.111 | 0.296 ± 0.128 |
| Fixed warm start | size | Small | 5 | 0.400 ± 0.400 | 0.400 ± 0.000 | 0.533 ± 0.231 |
| Grouped CV from scratch | contrast | Bright CH4 | 16 | 0.208 ± 0.072 | 0.167 ± 0.095 | 0.146 ± 0.036 |
| Grouped CV from scratch | contrast | Dark CH4 | 17 | 0.020 ± 0.034 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Grouped CV from scratch | contrast | Low RGB contrast | 39 | 0.171 ± 0.078 | 0.128 ± 0.026 | 0.162 ± 0.053 |
| Grouped CV from scratch | coverage | >70% | 72 | 0.144 ± 0.045 | 0.106 ± 0.029 | 0.120 ± 0.035 |
| Grouped CV from scratch | size | Large | 25 | 0.227 ± 0.101 | 0.173 ± 0.115 | 0.187 ± 0.061 |
| Grouped CV from scratch | size | Medium | 24 | 0.181 ± 0.087 | 0.125 ± 0.110 | 0.167 ± 0.110 |
| Grouped CV from scratch | size | Small | 23 | 0.014 ± 0.025 | 0.014 ± 0.025 | 0.000 ± 0.000 |

## Split and input audit

| Split | Train | Validation | Test | Exp. 1 train overlap in test |
|---|---|---|---|---|
| Fixed | PJ27, 28, 29, 30, 32, 36 | PJ31 | PJ33, 34 | None |
| Fold 1 | PJ28, 30, 32, 33, 34, 36 | PJ31 | PJ27, 29 | PJ27, 29 |
| Fold 2 | PJ27, 29, 30, 31, 34, 36 | PJ32 | PJ28, 33 | PJ28 |
| Fold 3 | PJ27, 28, 29, 32, 33, 36 | PJ31 | PJ30, 34 | PJ30 |
| Fold 4 | PJ28, 29, 30, 33, 34 | PJ27 | PJ31, 32, 36 | PJ32, 36 |

| Split | Exp. 1 training overlap in train | Exp. 1 training overlap in validation |
|---|---|---|
| Fixed | PJ27, 28, 29, 30, 32, 36 | None |
| Fold 1 | PJ28, 30, 32, 36 | None |
| Fold 2 | PJ27, 29, 30, 36 | PJ32 |
| Fold 3 | PJ27, 28, 29, 32, 36 | None |
| Fold 4 | PJ28, 29, 30 | PJ27 |

Track 1A used the Experiment 1 checkpoint and scored all 30 fixed test windows. Track 1B initialized from scratch. The fixed test and validation flybys had no overlap with Experiment 1 training. The 81 native 128×128 tensors contain 72 ellipses across nine flybys. Ten rows are standalone reviewed backgrounds and one additional reviewed region is merged into X0065. All 81 window tensors and annotations match across the fixed and grouped datasets. Original channel order is CH₄, R, G, B. The harness shares RGB pixels and the score mask across variants, zeros invalid methane, and uses no vortex masks in preprocessing.

Track 1A used 384×384 inputs and Track 1B used native 128×128 inputs. The paired radiances were rendered with a train-only log-RGB percentile stretch, quantized to 8 bits, and divided by 255. Experiment 1 used an RGB PNG source, so its value range and input size were reproduced, with a different source rendering. All arms used training-only H/V flips, AdamW at 3e-4, batch 8, 15 epochs, cosine annealing, and the repository score mask, local-peak suppression and box NMS. Best epochs maximize validation AP@50. Confidence cuts maximize validation F1 on a fixed grid. AP uses ranked pre-cut predictions with the repository .005 decoder floor. B standardizes CH₄ using training-only valid pixels. C uses valid-pixel window median and MAD, plus a train-only five-term regression on raw R, G, B and label-independent crop-center viewing angle. The angle is an approximation from Phase 4 projection coordinates and spacecraft position. A zero-output adapter preserved exact RGB output at initialization.

All 45 best checkpoints were reloaded into fresh models. Decoded test predictions matched exactly on replay. Variant D is pending the Experiment 4 checkpoints and split provenance. The historical gap weights overlap at least one test flyby in each grouped fold.

## Prediction overlays

The displayed methane variant is selected from mean validation AP@50 for each track. Examples use seed 0. Positive Δ means the methane arm matched more vortices than A. Negative Δ FP means the methane arm produced fewer false positives.

![Test prediction overlays](stage1_test_overlays.png)

| Track | Window | Methane arm | Δ matched | Δ false positives |
|---|---|---|---:|---:|
| Fixed warm start | S00075 | B | +0 | -2 |
| Fixed warm start | X0009 | B | -1 | +0 |
| Fixed warm start | X0085 | B | -1 | +0 |
| Grouped CV from scratch | X0150 | C | +0 | -3 |
| Grouped CV from scratch | X0069 | C | -1 | +1 |
| Grouped CV from scratch | X0240 | C | +0 | +1 |
