# Experiment 2 Stage 4 · Master cross-stage benchmark

All rows use the same four grouped folds and pool 81 windows and 72 vortices per seed. Reported intervals compare with the same architecture’s RGB arm. Stage 4 uses three seeds initially. A track expands to five only if its best initial arm exceeds the Stage 3B best five-seed mean and the matched seeds 0–2 bootstrap lower bound is positive.

Stage 2 permutation p-values for ellipse AP@50 were recomputed from its saved out-of-fold predictions. All stages use exact flyby permutations for the table. Stage 2 selected its operating cut on validation, and Stages 3, 3B and 4 used unaugmented fold-training predictions. The table retains each stage's operating point for F1 and matched geometry.

## Matched benchmarks

| Stage | Architecture | Pretraining Source | Input Variant | Seeds | Box AP@50 | Ellipse AP@50 | Ellipse AP@75 | Ellipse AP@50:95 | Ellipse F1 | Ellipse IoU | Center error (px) | Angle error (deg) | Paired Δ Ellipse AP@50 vs RGB [95% CI] | Permutation p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 2 | ResNet34-FPN | ImageNet-1K | RGB | 3 | 0.5185 ± 0.0766 | 0.3984 ± 0.0267 | 0.0249 ± 0.0338 | 0.1070 ± 0.0150 | 0.5125 ± 0.0468 | 0.6364 ± 0.0235 | 3.7057 ± 0.3325 | 27.3139 ± 6.5156 | — | — |
| Stage 2 | ResNet34-FPN | ImageNet-1K | Raw methane | 3 | 0.4386 ± 0.1730 | 0.4012 ± 0.2015 | 0.0157 ± 0.0218 | 0.1020 ± 0.0551 | 0.4596 ± 0.1849 | 0.6379 ± 0.0154 | 3.4588 ± 0.5288 | 32.1820 ± 3.8176 | +0.0028 [-0.1895, +0.1853] | 0.9336 |
| Stage 2 | ResNet34-FPN | ImageNet-1K | Detrended methane | 3 | 0.4830 ± 0.1049 | 0.4431 ± 0.1024 | 0.0236 ± 0.0186 | 0.1073 ± 0.0239 | 0.4802 ± 0.1309 | 0.6259 ± 0.0079 | 3.6661 ± 0.2606 | 28.6767 ± 3.7698 | +0.0447 [-0.0731, +0.1648] | 0.3477 |
| Stage 2 | ConvNeXt-Tiny-FPN | ImageNet-1K | RGB | 3 | 0.6689 ± 0.1203 | 0.5437 ± 0.0997 | 0.0399 ± 0.0249 | 0.1567 ± 0.0400 | 0.6297 ± 0.0776 | 0.6639 ± 0.0159 | 3.2805 ± 0.1745 | 20.3656 ± 1.7857 | — | — |
| Stage 2 | ConvNeXt-Tiny-FPN | ImageNet-1K | Raw methane | 3 | 0.6293 ± 0.1213 | 0.5417 ± 0.0525 | 0.0449 ± 0.0137 | 0.1615 ± 0.0153 | 0.6462 ± 0.0628 | 0.6653 ± 0.0148 | 3.5065 ± 0.0960 | 22.2055 ± 3.1193 | -0.0020 [-0.1635, +0.1132] | 0.9766 |
| Stage 2 | ConvNeXt-Tiny-FPN | ImageNet-1K | Detrended methane | 3 | 0.6962 ± 0.0629 | 0.5469 ± 0.0371 | 0.0495 ± 0.0064 | 0.1620 ± 0.0118 | 0.6550 ± 0.0207 | 0.6648 ± 0.0018 | 3.5439 ± 0.2339 | 21.3597 ± 0.5195 | +0.0032 [-0.1159, +0.1513] | 0.9062 |
| Stage 3 | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | RGB | 5 | 0.7479 ± 0.0064 | 0.7123 ± 0.0112 | 0.0597 ± 0.0089 | 0.2294 ± 0.0075 | 0.7789 ± 0.0227 | 0.6732 ± 0.0051 | 2.9050 ± 0.0762 | 18.9181 ± 0.8917 | — | — |
| Stage 3 | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Early fusion | 5 | 0.7498 ± 0.0072 | 0.7100 ± 0.0119 | 0.0604 ± 0.0081 | 0.2345 ± 0.0071 | 0.7735 ± 0.0199 | 0.6760 ± 0.0029 | 2.8971 ± 0.0501 | 19.0436 ± 0.6197 | -0.0023 [-0.0257, +0.0170] | 0.5312 |
| Stage 3 | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Gated methane | 5 | 0.7504 ± 0.0070 | 0.7087 ± 0.0077 | 0.0567 ± 0.0089 | 0.2279 ± 0.0093 | 0.7723 ± 0.0080 | 0.6737 ± 0.0022 | 2.8937 ± 0.0579 | 18.8395 ± 1.1503 | -0.0036 [-0.0255, +0.0115] | 0.8125 |
| Stage 3 | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Methane missing | 5 | 0.7502 ± 0.0055 | 0.7113 ± 0.0082 | 0.0572 ± 0.0094 | 0.2265 ± 0.0074 | 0.7735 ± 0.0095 | 0.6738 ± 0.0017 | 2.8918 ± 0.0358 | 18.9024 ± 1.1095 | -0.0011 [-0.0179, +0.0110] | 0.9375 |
| Stage 3 | ConvNeXt-Tiny-FPN + ResNet18 ellipse refiner | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | RGB refiner | 5 | 0.7504 ± 0.0070 | 0.7185 ± 0.0630 | 0.0491 ± 0.0136 | 0.2134 ± 0.0182 | 0.7725 ± 0.0400 | 0.6603 ± 0.0059 | 2.9404 ± 0.1168 | 25.3136 ± 4.9121 | +0.0062 [-0.0833, +0.0800] | 0.8516 |
| Stage 3 | ConvNeXt-Tiny-FPN + ResNet18 ellipse refiner | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Gated refiner | 5 | 0.7504 ± 0.0070 | 0.7363 ± 0.0191 | 0.0428 ± 0.0177 | 0.2306 ± 0.0068 | 0.7816 ± 0.0061 | 0.6631 ± 0.0026 | 2.9451 ± 0.1179 | 28.1732 ± 6.7020 | +0.0240 [-0.0486, +0.0723] | 0.4453 |
| Stage 3B | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | RGB | 5 | 0.8121 ± 0.0190 | 0.7877 ± 0.0233 | 0.1017 ± 0.0033 | 0.2718 ± 0.0120 | 0.8338 ± 0.0148 | 0.6898 ± 0.0030 | 2.9551 ± 0.0112 | 19.7625 ± 0.7645 | — | — |
| Stage 3B | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Early fusion | 5 | 0.8382 ± 0.0165 | 0.7955 ± 0.0246 | 0.1083 ± 0.0043 | 0.2829 ± 0.0114 | 0.8395 ± 0.0163 | 0.6925 ± 0.0031 | 2.9394 ± 0.0210 | 19.8886 ± 0.8469 | +0.0078 [-0.0003, +0.0308] | 0.0469 |
| Stage 3B | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Gated methane | 5 | 0.8220 ± 0.0268 | 0.7870 ± 0.0204 | 0.0941 ± 0.0032 | 0.2728 ± 0.0043 | 0.8338 ± 0.0135 | 0.6897 ± 0.0032 | 2.9575 ± 0.0165 | 19.9594 ± 0.7845 | -0.0008 [-0.0254, +0.0191] | 0.5312 |
| Stage 3B | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Methane missing | 5 | 0.8178 ± 0.0273 | 0.7915 ± 0.0273 | 0.0993 ± 0.0074 | 0.2724 ± 0.0070 | 0.8350 ± 0.0157 | 0.6893 ± 0.0035 | 2.9631 ± 0.0120 | 19.7522 ± 0.8395 | +0.0038 [-0.0010, +0.0120] | 0.2812 |
| Stage 3B | ConvNeXt-Tiny-FPN | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Frozen-RGB gated | 5 | 0.7951 ± 0.0074 | 0.7872 ± 0.0070 | 0.1240 ± 0.0142 | 0.2738 ± 0.0050 | 0.8114 ± 0.0061 | 0.6953 ± 0.0024 | 2.9443 ± 0.0536 | 20.8894 ± 0.6058 | -0.0005 [-0.0285, +0.0210] | 0.9531 |
| Stage 3B | ConvNeXt-Tiny-FPN + ResNet18 ellipse refiner | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | RGB refiner | 5 | 0.8220 ± 0.0268 | 0.7923 ± 0.0314 | 0.1082 ± 0.0081 | 0.2695 ± 0.0076 | 0.8367 ± 0.0178 | 0.6886 ± 0.0025 | 2.9516 ± 0.0151 | 18.6243 ± 0.8076 | +0.0046 [-0.0216, +0.0303] | 0.6875 |
| Stage 3B | ConvNeXt-Tiny-FPN + ResNet18 ellipse refiner | ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms | Gated refiner | 5 | 0.8220 ± 0.0268 | 0.7923 ± 0.0314 | 0.1082 ± 0.0081 | 0.2687 ± 0.0112 | 0.8367 ± 0.0178 | 0.6884 ± 0.0023 | 2.9512 ± 0.0155 | 18.2857 ± 0.9342 | +0.0046 [-0.0216, +0.0303] | 0.6875 |
| Stage 4 | DOFA-Base/16 FPN | DOFA-MAE EO | RGB | 3 | 0.5723 ± 0.0395 | 0.4817 ± 0.0395 | 0.0200 ± 0.0042 | 0.1475 ± 0.0121 | 0.4179 ± 0.1483 | 0.6666 ± 0.0121 | 3.4489 ± 0.2596 | 30.6100 ± 4.7970 | — | — |
| Stage 4 | DOFA-Base/16 FPN | DOFA-MAE EO | Raw methane | 3 | 0.5537 ± 0.0486 | 0.3769 ± 0.0230 | 0.0199 ± 0.0018 | 0.1116 ± 0.0036 | 0.4019 ± 0.0469 | 0.6630 ± 0.0143 | 3.2990 ± 0.4379 | 35.6176 ± 2.1927 | -0.1047 [-0.2328, +0.0044] | 0.0625 |
| Stage 4 | DOFA-Base/16 FPN | DOFA-MAE EO | Detrended methane | 3 | 0.4444 ± 0.1198 | 0.2866 ± 0.0574 | 0.0107 ± 0.0041 | 0.0756 ± 0.0295 | 0.3436 ± 0.1691 | 0.6356 ± 0.0304 | 3.2662 ± 0.5156 | 32.5510 ± 3.1771 | -0.1951 [-0.3501, -0.0619] | 0.0039 |
| Stage 4 | DINOv3 ConvNeXt-Tiny FPN | dinov3_convnext_tiny + fold-safe methane SSL for gated arm | RGB | 3 | 0.8225 ± 0.0238 | 0.6534 ± 0.0605 | 0.0620 ± 0.0252 | 0.2246 ± 0.0280 | 0.6595 ± 0.0220 | 0.6800 ± 0.0180 | 3.2784 ± 0.1145 | 19.7522 ± 1.7094 | — | — |
| Stage 4 | DINOv3 ConvNeXt-Tiny FPN | dinov3_convnext_tiny + fold-safe methane SSL for gated arm | Gated methane | 3 | 0.8465 ± 0.0194 | 0.7160 ± 0.0161 | 0.0776 ± 0.0171 | 0.2302 ± 0.0243 | 0.7201 ± 0.0258 | 0.6751 ± 0.0191 | 3.3260 ± 0.0843 | 18.0537 ± 1.1792 | +0.0625 [-0.0303, +0.2123] | 0.3242 |
| Stage 4 | DINOv3 ConvNeXt-Tiny FPN | dinov3_convnext_tiny + fold-safe methane SSL for gated arm | Methane missing | 3 | 0.8520 ± 0.0264 | 0.7057 ± 0.0029 | 0.0713 ± 0.0256 | 0.2312 ± 0.0319 | 0.7031 ± 0.0138 | 0.6790 ± 0.0151 | 3.3284 ± 0.1304 | 17.9025 ± 1.0017 | +0.0523 [-0.0433, +0.1878] | 0.2773 |
| Stage 4 | DFormerv2-S FPN | DFormerv2-S ImageNet-1K RGB-D | Zero-depth RGB control | 3 | 0.6975 ± 0.0076 | 0.5243 ± 0.0452 | 0.0117 ± 0.0119 | 0.1287 ± 0.0086 | 0.3153 ± 0.0256 | 0.6440 ± 0.0281 | 3.5328 ± 0.5000 | 25.7408 ± 3.5037 | — | — |
| Stage 4 | DFormerv2-S FPN | DFormerv2-S ImageNet-1K RGB-D | CH4 geometry proxy | 3 | 0.6243 ± 0.0679 | 0.4942 ± 0.0218 | 0.0134 ± 0.0164 | 0.1284 ± 0.0105 | 0.2918 ± 0.0670 | 0.6354 ± 0.0311 | 3.7046 ± 0.0568 | 31.6935 ± 3.9623 | -0.0301 [-0.1199, +0.0670] | 0.4023 |

## Verdict

Stage 3B best end-to-end reference: early, ellipse AP@50 0.7955. The best Stage 3B detector before refinement was early (0.7955).

The highest Stage 4 ellipse AP@50 was 0.7160 (dino, gated). 0 track(s) met the predefined clear-improvement rule.
- dofa: initial mean 0.4817. Matched initial-seed delta -0.3000 [-0.3689, -0.2132]. Did not meet the clear-improvement criterion.
- dino: initial mean 0.7160. Matched initial-seed delta -0.0657 [-0.1546, +0.0068]. Did not meet the clear-improvement criterion.
- dformerv2_small: initial mean 0.5243. Matched initial-seed delta -0.2574 [-0.3647, -0.1629]. Did not meet the clear-improvement criterion.

0 Stage 4 methane contrast(s) showed a positive paired interval and a Holm-adjusted permutation p below 0.05.


Earlier detector-only RGB+CH4 comparisons with a positive interval and nominal p < 0.05: none.

## Contrast-stratified ellipse recall

Recall uses matched ellipses at IoU 0.50 and each model's saved confidence cut. Methane bright and dark denote annulus-normalized contrasts at or beyond +1 and -1 MAD, respectively. The fold-training median visible contrast separates low and high visible contrast.

| Stratum | Vortices | Stage 3B | Best Stage 4 |
|---|---|---|---|
| Neutral | 45 | 0.8178 ± 0.0186 | 0.7259 ± 0.0339 |
| Low visible contrast | 39 | 0.8410 ± 0.0215 | 0.7009 ± 0.0296 |
| High visible contrast | 33 | 0.7515 ± 0.0332 | 0.5758 ± 0.0303 |
| Dark | 13 | 0.7538 ± 0.0344 | 0.4872 ± 0.0444 |
| Bright | 14 | 0.7857 ± 0.0714 | 0.5238 ± 0.0412 |

## Per-flyby ellipse AP@50

| Flyby | Stage 3B best | Stage 4 best |
|---|---|---|
| PJ27 | 0.9010 ± 0.0000 | 0.8908 ± 0.0104 |
| PJ28 | 0.9050 ± 0.1302 | 0.6818 ± 0.0697 |
| PJ29 | 0.7171 ± 0.0000 | 0.4909 ± 0.0934 |
| PJ30 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| PJ32 | 0.7432 ± 0.0822 | 0.5339 ± 0.0351 |
| PJ33 | 0.6719 ± 0.0645 | 0.6869 ± 0.0891 |
| PJ34 | 0.8219 ± 0.0052 | 0.8296 ± 0.0581 |
| PJ36 | 0.8515 ± 0.0000 | 0.7368 ± 0.1304 |

## Selection and methane adaptation

| Architecture | Min selected epoch | Max selected epoch | Flybys with changes | Changed window-arm-seed trials | Total window-arm-seed trials |
|---|---|---|---|---|---|
| dofa | 14 | 60 | 9 | 486 | 486 |
| dino | 17 | 60 | 9 | 243 | 243 |
| dformerv2_small | 27 | 60 | 9 | 243 | 243 |

## Reproducibility

DOFA and DINO used 224-pixel inputs. DFormerv2 used native 128-pixel inputs.
The DOFA and DFormerv2 controls received the same decoder validity mask as their methane arms. All completed Stage 4 rows passed fresh checkpoint reload and exact decoded replay. Selected epochs and methane forward effects are in the separate audits. DFormer geometry uses standardized methane radiance as a relative cloud-height proxy.

