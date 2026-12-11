# Experiment 2 Stage 3 · JOVIS-CH₄

Four grouped, flyby-disjoint folds and five seeds. Every seed pools 81 out-of-fold windows and 72 vortices. The 60 fitted detectors, 20 missing-modality replays, and 40 refinement runs passed exact checkpoint replay checks.

## Disjoint RGB transfer

ImageNet initialization retains the random detection head. The Jupiter-pretrained head used only RGB from outside the Experiment 2 flybys. Score cuts use the disjoint RGB training subset. Paired RGB stretches use each evaluation fold’s training windows.

| Initialization | Box AP@50 | Ellipse AP@50 | Ellipse F1 |
|---|---|---|---|
| imagenet_initialization | 0.0000 | 0.0000 | 0.0000 |
| jupiter_pretrained | 0.6264 | 0.5953 | 0.6977 |

## Training and evaluation protocol

Detector training uses 80 epochs, five warmup epochs, cosine decay, AdamW, EMA decay 0.99, independent H/V flips, and mild RGB jitter. Validation ellipse AP@50 ranks EMA checkpoints. Ties favor earlier epochs. The three top EMA states are averaged. A fixed grid is applied to unaugmented training predictions to select maximum ellipse F1; validation and test labels do not select the confidence threshold. The uncertainty tables use four-view probability-map TTA for every detector arm.

In Arm 4, local methane, residual methane, and validity are all set to zero on the trained Arm 3 model. The checkpoint and locked training-derived cut remain those of Arm 3. Refiner crops use Arm 3 proposals with shared box scores and retain the original ellipse if a proposed refined center is outside the score mask.

Validation tied early in some folds. 30 of 60 fitted detectors selected epochs 1, 2, and 3. These selected checkpoints reflect early adaptation even though every detector ran its full schedule.

## Methane SSL cohort audit

| Fold | Flyby-excluded | Angle-excluded after flyby filter | Used | Excluded flybys |
|---|---|---|---|---|
| fold_1 | 195 | 49 | 451 | 27, 29, 31 |
| fold_2 | 220 | 57 | 418 | 28, 32, 33 |
| fold_3 | 174 | 60 | 461 | 30, 31, 34 |
| fold_4 | 298 | 45 | 352 | 27, 31, 32, 36 |

## Main benchmarks

Values are mean ± sample SD across seeds. Δ and 95% intervals pair both flybys and seeds in 2,000 bootstrap samples. The exact paired permutation test swaps whole flybys across all paired seeds and recalculates pooled metrics for each of the 512 assignments. Matched geometry uses ellipse IoU ≥ 0.50 at the locked confidence cutoff. P-values are unadjusted.

### Box detection

| Arm | AP@50 | AP@75 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|---|
| RGB | 0.7479 ± 0.0064 | 0.0625 ± 0.0139 | 0.2557 ± 0.0034 | 0.8066 ± 0.0172 | 0.9006 ± 0.0080 | 0.7306 ± 0.0252 | 0.0716 ± 0.0055 |
| early | 0.7498 ± 0.0072 <br>Δ +0.0020 [-0.0020, +0.0122] · p=0.7500 | 0.0572 ± 0.0033 <br>Δ -0.0053 [-0.0226, +0.0027] · p=0.7344 | 0.2551 ± 0.0010 <br>Δ -0.0006 [-0.0070, +0.0042] · p=0.5547 | 0.8071 ± 0.0209 <br>Δ +0.0005 [-0.0125, +0.0136] · p=1.0000 | 0.8980 ± 0.0108 <br>Δ -0.0027 [-0.0158, +0.0018] · p=0.7500 | 0.7333 ± 0.0317 <br>Δ +0.0028 [-0.0159, +0.0203] · p=1.0000 | 0.0741 ± 0.0087 <br>Δ +0.0025 [+0.0000, +0.0128] · p=1.0000 |
| gated | 0.7504 ± 0.0070 <br>Δ +0.0025 [+0.0000, +0.0126] · p=0.5000 | 0.0589 ± 0.0114 <br>Δ -0.0036 [-0.0102, +0.0084] · p=0.5000 | 0.2577 ± 0.0039 <br>Δ +0.0020 [-0.0006, +0.0087] · p=0.0938 | 0.8030 ± 0.0078 <br>Δ -0.0035 [-0.0195, +0.0053] · p=1.0000 | 0.9000 ± 0.0070 <br>Δ -0.0006 [-0.0029, +0.0011] · p=1.0000 | 0.7250 ± 0.0116 <br>Δ -0.0056 [-0.0286, +0.0070] · p=1.0000 | 0.0716 ± 0.0055 <br>Δ +0.0000 [+0.0000, +0.0000] · p=1.0000 |
| missing | 0.7502 ± 0.0055 <br>Δ +0.0023 [-0.0001, +0.0126] · p=0.5000 | 0.0680 ± 0.0126 <br>Δ +0.0055 [-0.0034, +0.0216] · p=0.6250 | 0.2548 ± 0.0035 <br>Δ -0.0009 [-0.0058, +0.0059] · p=0.8125 | 0.8043 ± 0.0094 <br>Δ -0.0023 [-0.0189, +0.0080] · p=1.0000 | 0.9031 ± 0.0091 <br>Δ +0.0025 [-0.0025, +0.0165] · p=1.0000 | 0.7250 ± 0.0116 <br>Δ -0.0056 [-0.0286, +0.0070] · p=1.0000 | 0.0691 ± 0.0068 <br>Δ -0.0025 [-0.0129, +0.0000] · p=1.0000 |
| refiner_rgb | 0.7504 ± 0.0070 <br>Δ +0.0025 [+0.0000, +0.0126] · p=0.5000 | 0.0589 ± 0.0114 <br>Δ -0.0036 [-0.0102, +0.0084] · p=0.5000 | 0.2577 ± 0.0039 <br>Δ +0.0020 [-0.0006, +0.0087] · p=0.0938 | 0.8030 ± 0.0078 <br>Δ -0.0035 [-0.0195, +0.0053] · p=1.0000 | 0.9000 ± 0.0070 <br>Δ -0.0006 [-0.0029, +0.0011] · p=1.0000 | 0.7250 ± 0.0116 <br>Δ -0.0056 [-0.0286, +0.0070] · p=1.0000 | 0.0716 ± 0.0055 <br>Δ +0.0000 [+0.0000, +0.0000] · p=1.0000 |
| refiner_gated | 0.7504 ± 0.0070 <br>Δ +0.0025 [+0.0000, +0.0126] · p=0.5000 | 0.0589 ± 0.0114 <br>Δ -0.0036 [-0.0102, +0.0084] · p=0.5000 | 0.2577 ± 0.0039 <br>Δ +0.0020 [-0.0006, +0.0087] · p=0.0938 | 0.8030 ± 0.0078 <br>Δ -0.0035 [-0.0195, +0.0053] · p=1.0000 | 0.9000 ± 0.0070 <br>Δ -0.0006 [-0.0029, +0.0011] · p=1.0000 | 0.7250 ± 0.0116 <br>Δ -0.0056 [-0.0286, +0.0070] · p=1.0000 | 0.0716 ± 0.0055 <br>Δ +0.0000 [+0.0000, +0.0000] · p=1.0000 |

### Ellipse detection

| Arm | AP@50 | AP@75 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|---|
| RGB | 0.7123 ± 0.0112 | 0.0597 ± 0.0089 | 0.2294 ± 0.0075 | 0.7789 ± 0.0227 | 0.8696 ± 0.0120 | 0.7056 ± 0.0301 | 0.0938 ± 0.0068 |
| early | 0.7100 ± 0.0119 <br>Δ -0.0023 [-0.0257, +0.0170] · p=0.5312 | 0.0604 ± 0.0081 <br>Δ +0.0007 [-0.0067, +0.0099] · p=0.7500 | 0.2345 ± 0.0071 <br>Δ +0.0052 [-0.0014, +0.0156] · p=0.4609 | 0.7735 ± 0.0199 <br>Δ -0.0054 [-0.0274, +0.0116] · p=0.2500 | 0.8607 ± 0.0156 <br>Δ -0.0090 [-0.0358, +0.0024] · p=0.1250 | 0.7028 ± 0.0288 <br>Δ -0.0028 [-0.0265, +0.0177] · p=1.0000 | 0.1012 ± 0.0135 <br>Δ +0.0074 [+0.0000, +0.0282] · p=0.2500 |
| gated | 0.7087 ± 0.0077 <br>Δ -0.0036 [-0.0255, +0.0115] · p=0.8125 | 0.0567 ± 0.0089 <br>Δ -0.0030 [-0.0127, +0.0099] · p=0.2500 | 0.2279 ± 0.0093 <br>Δ -0.0015 [-0.0066, +0.0077] · p=0.2969 | 0.7723 ± 0.0080 <br>Δ -0.0066 [-0.0291, +0.0054] · p=0.5000 | 0.8655 ± 0.0068 <br>Δ -0.0041 [-0.0214, +0.0014] · p=0.5000 | 0.6972 ± 0.0116 <br>Δ -0.0083 [-0.0353, +0.0070] · p=0.5000 | 0.0963 ± 0.0055 <br>Δ +0.0025 [+0.0000, +0.0146] · p=1.0000 |
| missing | 0.7113 ± 0.0082 <br>Δ -0.0011 [-0.0179, +0.0110] · p=0.9375 | 0.0572 ± 0.0094 <br>Δ -0.0025 [-0.0112, +0.0062] · p=0.1250 | 0.2265 ± 0.0074 <br>Δ -0.0028 [-0.0086, +0.0030] · p=0.2031 | 0.7735 ± 0.0095 <br>Δ -0.0054 [-0.0280, +0.0077] · p=0.5000 | 0.8685 ± 0.0091 <br>Δ -0.0011 [-0.0186, +0.0147] · p=0.7500 | 0.6972 ± 0.0116 <br>Δ -0.0083 [-0.0345, +0.0070] · p=0.5000 | 0.0938 ± 0.0068 <br>Δ +0.0000 [-0.0121, +0.0135] · p=1.0000 |
| refiner_rgb | 0.7185 ± 0.0630 <br>Δ +0.0062 [-0.0833, +0.0800] · p=0.8516 | 0.0491 ± 0.0136 <br>Δ -0.0106 [-0.0430, +0.0318] · p=0.5469 | 0.2134 ± 0.0182 <br>Δ -0.0160 [-0.0481, +0.0160] · p=0.2070 | 0.7725 ± 0.0400 <br>Δ -0.0064 [-0.0650, +0.0538] · p=0.8438 | 0.8660 ± 0.0501 <br>Δ -0.0036 [-0.0660, +0.0631] · p=0.9062 | 0.6972 ± 0.0332 <br>Δ -0.0083 [-0.0652, +0.0487] · p=0.8438 | 0.0963 ± 0.0374 <br>Δ +0.0025 [-0.0452, +0.0495] · p=1.0000 |
| refiner_gated | 0.7363 ± 0.0191 <br>Δ +0.0240 [-0.0486, +0.0723] · p=0.4453 | 0.0428 ± 0.0177 <br>Δ -0.0169 [-0.0521, +0.0365] · p=0.3906 | 0.2306 ± 0.0068 <br>Δ +0.0012 [-0.0313, +0.0355] · p=0.9648 | 0.7816 ± 0.0061 <br>Δ +0.0027 [-0.0538, +0.0532] · p=0.9062 | 0.8760 ± 0.0126 <br>Δ +0.0064 [-0.0515, +0.0598] · p=0.8125 | 0.7056 ± 0.0062 <br>Δ +0.0000 [-0.0542, +0.0489] · p=1.0000 | 0.0889 ± 0.0103 <br>Δ -0.0049 [-0.0442, +0.0364] · p=0.9062 |

### Ellipse geometry

| Arm | Ellipse IoU | Center error (px) | Major-axis error (%) | Minor-axis error (%) | Orientation error (°) |
|---|---|---|---|---|---|
| RGB | 0.6732 ± 0.0051 | 2.9050 ± 0.0762 | 14.7310 ± 0.1906 | 14.7024 ± 0.5113 | 18.9181 ± 0.8917 |
| early | 0.6760 ± 0.0029 <br>Δ +0.0028 [+0.0000, +0.0073] · p=0.0898 | 2.8971 ± 0.0501 <br>Δ -0.0079 [-0.0744, +0.0365] · p=0.8711 | 14.3672 ± 0.1450 <br>Δ -0.3638 [-1.0325, -0.0074] · p=0.1289 | 14.2577 ± 0.3996 <br>Δ -0.4447 [-1.1495, +0.0082] · p=0.1914 | 19.0436 ± 0.6197 <br>Δ +0.1255 [-0.2808, +0.7009] · p=0.2461 |
| gated | 0.6737 ± 0.0022 <br>Δ +0.0005 [-0.0038, +0.0058] · p=0.5195 | 2.8937 ± 0.0579 <br>Δ -0.0113 [-0.0505, +0.0094] · p=0.0859 | 14.7658 ± 0.1802 <br>Δ +0.0348 [-0.6138, +0.4919] · p=0.8008 | 14.7219 ± 0.3607 <br>Δ +0.0194 [-0.6148, +0.5148] · p=0.8867 | 18.8395 ± 1.1503 <br>Δ -0.0787 [-0.6099, +0.4717] · p=0.6055 |
| missing | 0.6738 ± 0.0017 <br>Δ +0.0006 [-0.0034, +0.0051] · p=0.5156 | 2.8918 ± 0.0358 <br>Δ -0.0132 [-0.0754, +0.0206] · p=0.5547 | 14.7767 ± 0.0398 <br>Δ +0.0457 [-0.2340, +0.3819] · p=0.7070 | 14.6576 ± 0.3168 <br>Δ -0.0449 [-0.5418, +0.2848] · p=0.5820 | 18.9024 ± 1.1095 <br>Δ -0.0158 [-0.4992, +0.5337] · p=0.8711 |
| refiner_rgb | 0.6603 ± 0.0059 <br>Δ -0.0129 [-0.0278, +0.0054] · p=0.1445 | 2.9404 ± 0.1168 <br>Δ +0.0354 [-0.2137, +0.2732] · p=0.7461 | 15.4019 ± 0.8046 <br>Δ +0.6709 [-1.7027, +2.8316] · p=0.5391 | 18.6587 ± 0.8279 <br>Δ +3.9562 [+0.7174, +6.3619] · p=0.0469 | 25.3136 ± 4.9121 <br>Δ +6.3955 [+0.5256, +13.2274] · p=0.0703 |
| refiner_gated | 0.6631 ± 0.0026 <br>Δ -0.0101 [-0.0236, +0.0094] · p=0.2891 | 2.9451 ± 0.1179 <br>Δ +0.0401 [-0.2474, +0.3117] · p=0.7969 | 14.7788 ± 0.9755 <br>Δ +0.0478 [-2.5680, +1.8455] · p=0.9648 | 19.1230 ± 0.3033 <br>Δ +4.4206 [+1.0361, +7.0018] · p=0.0586 | 28.1732 ± 6.7020 <br>Δ +9.2551 [+1.5317, +16.8841] · p=0.0039 |

## Paired refiner comparisons

The refiners keep Arm 3’s original box and confidence score and update its oriented ellipse. Exact box metrics are therefore unchanged relative to Arm 3.

| Arm | Metric | Δ vs. unrefined Arm 3 | 95% CI |
|---|---|---|---|
| refiner_rgb | AP@50 | 0.0098 | [-0.0800, 0.0853] |
| refiner_rgb | AP@75 | -0.0076 | [-0.0434, 0.0307] |
| refiner_rgb | AP@50:95 | -0.0146 | [-0.0469, 0.0163] |
| refiner_rgb | F1 | 0.0002 | [-0.0579, 0.0597] |
| refiner_rgb | Precision | 0.0005 | [-0.0625, 0.0667] |
| refiner_rgb | Recall | 0.0000 | [-0.0538, 0.0546] |
| refiner_rgb | FP/window | 0.0000 | [-0.0488, 0.0473] |
| refiner_rgb | Ellipse IoU | -0.0134 | [-0.0281, 0.0038] |
| refiner_rgb | Center error (px) | 0.0467 | [-0.1863, 0.2785] |
| refiner_rgb | Major-axis error (%) | 0.6362 | [-1.4712, 2.7600] |
| refiner_rgb | Minor-axis error (%) | 3.9368 | [0.8514, 6.1137] |
| refiner_rgb | Orientation error (°) | 6.4741 | [0.6807, 12.8420] |
| refiner_gated | AP@50 | 0.0276 | [-0.0504, 0.0802] |
| refiner_gated | AP@75 | -0.0139 | [-0.0518, 0.0379] |
| refiner_gated | AP@50:95 | 0.0027 | [-0.0305, 0.0345] |
| refiner_gated | F1 | 0.0093 | [-0.0421, 0.0590] |
| refiner_gated | Precision | 0.0105 | [-0.0474, 0.0648] |
| refiner_gated | Recall | 0.0083 | [-0.0389, 0.0546] |
| refiner_gated | FP/window | -0.0074 | [-0.0500, 0.0333] |
| refiner_gated | Ellipse IoU | -0.0106 | [-0.0239, 0.0076] |
| refiner_gated | Center error (px) | 0.0514 | [-0.2238, 0.3197] |
| refiner_gated | Major-axis error (%) | 0.0130 | [-2.5169, 1.7464] |
| refiner_gated | Minor-axis error (%) | 4.4012 | [1.1309, 6.7948] |
| refiner_gated | Orientation error (°) | 9.3338 | [1.8352, 16.7956] |

## Per-flyby ellipse AP@50

| Flyby | Windows | Vortices | RGB | early | gated | missing | refiner_rgb | refiner_gated |
|---|---|---|---|---|---|---|---|---|
| PJ27 | 13 | 10 | 0.8020 ± 0.0000 | 0.8020 ± 0.0000 | 0.8020 ± 0.0000 | 0.8020 ± 0.0000 | 0.8342 ± 0.1493 | 0.8768 ± 0.0541 |
| PJ28 | 5 | 5 | 0.8495 ± 0.1383 | 0.8495 ± 0.1383 | 0.8178 ± 0.1762 | 0.8495 ± 0.1383 | 0.9050 ± 0.1302 | 0.8970 ± 0.1417 |
| PJ29 | 7 | 8 | 0.7341 ± 0.0000 | 0.7341 ± 0.0000 | 0.7341 ± 0.0000 | 0.7341 ± 0.0000 | 0.8178 ± 0.1196 | 0.8405 ± 0.0689 |
| PJ30 | 3 | 2 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 8 | 6 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.8158 ± 0.1681 | 0.8158 ± 0.1681 |
| PJ32 | 8 | 7 | 0.3772 ± 0.0190 | 0.3634 ± 0.0155 | 0.3772 ± 0.0190 | 0.3772 ± 0.0190 | 0.4347 ± 0.0953 | 0.4017 ± 0.1002 |
| PJ33 | 15 | 13 | 0.6455 ± 0.0708 | 0.6576 ± 0.0686 | 0.6614 ± 0.0434 | 0.6594 ± 0.0873 | 0.6631 ± 0.0929 | 0.6878 ± 0.0728 |
| PJ34 | 15 | 14 | 0.7764 ± 0.0000 | 0.7764 ± 0.0000 | 0.7764 ± 0.0000 | 0.7764 ± 0.0000 | 0.8120 ± 0.0325 | 0.8239 ± 0.0266 |
| PJ36 | 7 | 7 | 0.7023 ± 0.0834 | 0.6650 ± 0.0000 | 0.7023 ± 0.0834 | 0.6650 ± 0.0000 | 0.6455 ± 0.0922 | 0.6792 ± 0.0753 |

## Stratified ellipse recall

| Group | Vortices | RGB | early | gated | missing | refiner_rgb | refiner_gated |
|---|---|---|---|---|---|---|---|
| Bright | 14 | 0.6571 | 0.6571 | 0.6429 | 0.6571 | 0.7286 | 0.7286 |
| Dark | 13 | 0.6615 | 0.6615 | 0.6615 | 0.6615 | 0.7385 | 0.7385 |
| Neutral | 45 | 0.7333 | 0.7289 | 0.7244 | 0.7200 | 0.6756 | 0.6889 |
| Large | 25 | 0.8640 | 0.8640 | 0.8640 | 0.8560 | 0.8800 | 0.8960 |
| Medium | 24 | 0.5833 | 0.5833 | 0.5833 | 0.5833 | 0.5500 | 0.5583 |
| Small | 23 | 0.6609 | 0.6522 | 0.6348 | 0.6435 | 0.6522 | 0.6522 |
| High RGB contrast | 33 | 0.5818 | 0.5879 | 0.5818 | 0.5818 | 0.6242 | 0.6242 |
| Low RGB contrast | 39 | 0.8103 | 0.8000 | 0.7949 | 0.7949 | 0.7590 | 0.7744 |

## Vertical morphology

RGB-only leave-one-flyby-out R² 0.740. Spearman rho 0.855. Within-flyby permutation p 0.0005. BIC selected 1 mixture components. The phenotype gallery includes 4 visible look-alike pairs.

[Phenotype report](phenotyping/report.md)

![Final presentation overlays](final_presentation_overlays.png)
