# JOVIS Experiment 2 · Stage 2

**72 runs completed.** ResNet34-FPN and ConvNeXt-Tiny-FPN, variants A–C, four flyby-disjoint folds, seeds 0–2.

The December 10 Experiment 4 checkpoints overlap at least one test flyby in every grouped fold. D is evaluated separately in the [fixed PJ33/PJ34 A to D comparison](fixed_gap/report.md).

See the [Stage 1 record](stage1_report.md), [paired Stage 1 deltas](stage1_comparison.csv), [Stage 1 strata](stage1_stratified_recall.csv) and [60-epoch diagnostic](track1a_diagnostic.md).

## Pooled out-of-fold results

Each seed pools 81 test windows and 72 labeled vortices. Entries show mean ± sample SD across seeds. B/C paired deltas and 95% percentile intervals use 2,000 paired flyby-and-seed bootstrap draws. Geometry is conditional on one-to-one ellipse IoU ≥ 0.50 matches at the locked confidence cut. Missing geometry is omitted from paired draws and counted in the CSV.

### Box detection

| Architecture | Variant | AP@50 | AP@75 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|---|---|
| resnet34 | A | 0.5185 ± 0.0766 | 0.0194 ± 0.0265 | 0.1361 ± 0.0215 | 0.5978 ± 0.0627 | 0.6550 ± 0.0698 | 0.5509 ± 0.0642 | 0.2593 ± 0.0642 |
| resnet34 | B | 0.4386 ± 0.1730 <br>Δ -0.0798 [-0.1982, +0.0514] | 0.0194 ± 0.0125 <br>Δ +0.0000 [-0.0542, +0.0477] | 0.1233 ± 0.0516 <br>Δ -0.0128 [-0.0759, +0.0310] | 0.4945 ± 0.1480 <br>Δ -0.1033 [-0.1940, +0.0228] | 0.5732 ± 0.1664 <br>Δ -0.0819 [-0.2349, +0.1162] | 0.4398 ± 0.1391 <br>Δ -0.1111 [-0.2237, +0.0192] | 0.2963 ± 0.1497 <br>Δ +0.0370 [-0.1620, +0.2619] |
| resnet34 | C | 0.4830 ± 0.1049 <br>Δ -0.0354 [-0.1311, +0.0597] | 0.0127 ± 0.0029 <br>Δ -0.0066 [-0.0521, +0.0283] | 0.1308 ± 0.0393 <br>Δ -0.0054 [-0.0542, +0.0398] | 0.5229 ± 0.1106 <br>Δ -0.0749 [-0.1914, +0.0212] | 0.6056 ± 0.1028 <br>Δ -0.0495 [-0.1825, +0.0812] | 0.4630 ± 0.1197 <br>Δ -0.0880 [-0.2420, +0.0423] | 0.2634 ± 0.0583 <br>Δ +0.0041 [-0.1245, +0.1581] |
| convnext_tiny | A | 0.6689 ± 0.1203 | 0.0319 ± 0.0228 | 0.2127 ± 0.0382 | 0.7135 ± 0.1050 | 0.7751 ± 0.1620 | 0.6667 ± 0.0722 | 0.1893 ± 0.1685 |
| convnext_tiny | B | 0.6293 ± 0.1213 <br>Δ -0.0396 [-0.1667, +0.0662] | 0.0527 ± 0.0105 <br>Δ +0.0208 [-0.0529, +0.0912] | 0.2026 ± 0.0206 <br>Δ -0.0101 [-0.0655, +0.0391] | 0.7007 ± 0.1234 <br>Δ -0.0128 [-0.1598, +0.1045] | 0.7628 ± 0.1242 <br>Δ -0.0123 [-0.1806, +0.1476] | 0.6481 ± 0.1213 <br>Δ -0.0185 [-0.1581, +0.1270] | 0.1770 ± 0.0876 <br>Δ -0.0123 [-0.1963, +0.1429] |
| convnext_tiny | C | 0.6962 ± 0.0629 <br>Δ +0.0273 [-0.0651, +0.1245] | 0.0455 ± 0.0123 <br>Δ +0.0136 [-0.0440, +0.0628] | 0.2157 ± 0.0222 <br>Δ +0.0030 [-0.0423, +0.0463] | 0.7442 ± 0.0693 <br>Δ +0.0307 [-0.0418, +0.1051] | 0.8112 ± 0.0753 <br>Δ +0.0360 [-0.0964, +0.1707] | 0.6898 ± 0.0814 <br>Δ +0.0231 [-0.0648, +0.1290] | 0.1440 ± 0.0609 <br>Δ -0.0453 [-0.2077, +0.1045] |

### Ellipse detection

| Architecture | Variant | AP@50 | AP@75 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|---|---|
| resnet34 | A | 0.3984 ± 0.0267 | 0.0249 ± 0.0338 | 0.1070 ± 0.0150 | 0.5125 ± 0.0468 | 0.5617 ± 0.0545 | 0.4722 ± 0.0481 | 0.3292 ± 0.0583 |
| resnet34 | B | 0.4012 ± 0.2015 <br>Δ +0.0028 [-0.1895, +0.1853] | 0.0157 ± 0.0218 <br>Δ -0.0092 [-0.0819, +0.0396] | 0.1020 ± 0.0551 <br>Δ -0.0051 [-0.0713, +0.0472] | 0.4596 ± 0.1849 <br>Δ -0.0529 [-0.2036, +0.1105] | 0.5266 ± 0.1970 <br>Δ -0.0351 [-0.1852, +0.1418] | 0.4120 ± 0.1759 <br>Δ -0.0602 [-0.2289, +0.1206] | 0.3210 ± 0.1375 <br>Δ -0.0082 [-0.1784, +0.2071] |
| resnet34 | C | 0.4431 ± 0.1024 <br>Δ +0.0447 [-0.0731, +0.1648] | 0.0236 ± 0.0186 <br>Δ -0.0013 [-0.0629, +0.0436] | 0.1073 ± 0.0239 <br>Δ +0.0003 [-0.0538, +0.0377] | 0.4802 ± 0.1309 <br>Δ -0.0323 [-0.1607, +0.0811] | 0.5549 ± 0.1284 <br>Δ -0.0068 [-0.1262, +0.1375] | 0.4259 ± 0.1349 <br>Δ -0.0463 [-0.2037, +0.0901] | 0.2963 ± 0.0687 <br>Δ -0.0329 [-0.1684, +0.1065] |
| convnext_tiny | A | 0.5437 ± 0.0997 | 0.0399 ± 0.0249 | 0.1567 ± 0.0400 | 0.6297 ± 0.0776 | 0.6847 ± 0.1379 | 0.5880 ± 0.0350 | 0.2593 ± 0.1614 |
| convnext_tiny | B | 0.5417 ± 0.0525 <br>Δ -0.0020 [-0.1635, +0.1132] | 0.0449 ± 0.0137 <br>Δ +0.0050 [-0.0389, +0.0643] | 0.1615 ± 0.0153 <br>Δ +0.0048 [-0.0463, +0.0406] | 0.6462 ± 0.0628 <br>Δ +0.0166 [-0.1220, +0.0992] | 0.7042 ± 0.0612 <br>Δ +0.0195 [-0.1432, +0.1772] | 0.5972 ± 0.0636 <br>Δ +0.0093 [-0.1111, +0.1196] | 0.2222 ± 0.0428 <br>Δ -0.0370 [-0.2320, +0.1146] |
| convnext_tiny | C | 0.5469 ± 0.0371 <br>Δ +0.0032 [-0.1159, +0.1513] | 0.0495 ± 0.0064 <br>Δ +0.0096 [-0.0311, +0.0762] | 0.1620 ± 0.0118 <br>Δ +0.0053 [-0.0401, +0.0539] | 0.6550 ± 0.0207 <br>Δ +0.0253 [-0.0646, +0.1179] | 0.7149 ± 0.0461 <br>Δ +0.0302 [-0.1307, +0.1911] | 0.6065 ± 0.0350 <br>Δ +0.0185 [-0.0617, +0.0957] | 0.2181 ± 0.0583 <br>Δ -0.0412 [-0.2299, +0.1515] |

### Ellipse geometry

| Architecture | Variant | Ellipse IoU | Center error (px) | Major-axis error (%) | Minor-axis error (%) | Orientation error (°) |
|---|---|---|---|---|---|---|
| resnet34 | A | 0.6364 ± 0.0235 | 3.7057 ± 0.3325 | 16.6699 ± 1.6457 | 15.9930 ± 3.0296 | 27.3139 ± 6.5156 |
| resnet34 | B | 0.6379 ± 0.0154 <br>Δ +0.0015 [-0.0285, +0.0287] | 3.4588 ± 0.5288 <br>Δ -0.2469 [-0.8212, +0.2705] | 15.0981 ± 1.5100 <br>Δ -1.5718 [-5.7919, +2.9893] | 16.2775 ± 0.8685 <br>Δ +0.2845 [-4.7340, +4.8252] | 32.1820 ± 3.8176 <br>Δ +4.8681 [-5.5759, +16.3923] |
| resnet34 | C | 0.6259 ± 0.0079 <br>Δ -0.0105 [-0.0453, +0.0204] | 3.6661 ± 0.2606 <br>Δ -0.0397 [-0.5444, +0.4985] | 15.4751 ± 1.5111 <br>Δ -1.1947 [-5.7061, +2.3718] | 16.5345 ± 1.7595 <br>Δ +0.5415 [-4.6273, +5.0725] | 28.6767 ± 3.7698 <br>Δ +1.3627 [-6.2109, +8.6177] |
| convnext_tiny | A | 0.6639 ± 0.0159 | 3.2805 ± 0.1745 | 15.3991 ± 1.6806 | 16.4850 ± 2.0484 | 20.3656 ± 1.7857 |
| convnext_tiny | B | 0.6653 ± 0.0148 <br>Δ +0.0014 [-0.0150, +0.0192] | 3.5065 ± 0.0960 <br>Δ +0.2260 [-0.2360, +0.7077] | 15.3993 ± 1.6290 <br>Δ +0.0002 [-2.2599, +2.8146] | 15.6164 ± 1.3514 <br>Δ -0.8686 [-3.9995, +1.7813] | 22.2055 ± 3.1193 <br>Δ +1.8399 [-5.1728, +10.7988] |
| convnext_tiny | C | 0.6648 ± 0.0018 <br>Δ +0.0009 [-0.0212, +0.0214] | 3.5439 ± 0.2339 <br>Δ +0.2634 [-0.1905, +0.7242] | 15.0516 ± 0.5043 <br>Δ -0.3475 [-3.3608, +3.2091] | 16.0354 ± 0.6863 <br>Δ -0.4495 [-3.2772, +3.5651] | 21.3597 ± 0.5195 <br>Δ +0.9942 [-4.4628, +6.9171] |

## Per-flyby AP@50

Full per-flyby results are in [per_flyby.csv](per_flyby.csv).

### resnet34 · box

| Flyby | Windows | Vortices | A | B | C |
|---|---|---|---|---|---|
| PJ27 | 13 | 10 | 0.4768 ± 0.0354 | 0.5267 ± 0.1131 | 0.4672 ± 0.1452 |
| PJ28 | 5 | 5 | 0.7492 ± 0.0229 | 0.4640 ± 0.2258 | 0.8020 ± 0.1980 |
| PJ29 | 7 | 8 | 0.6804 ± 0.1766 | 0.6931 ± 0.1870 | 0.6979 ± 0.1503 |
| PJ30 | 3 | 2 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 8 | 6 | 0.6814 ± 0.2365 | 0.5778 ± 0.3672 | 0.6344 ± 0.0605 |
| PJ32 | 8 | 7 | 0.4262 ± 0.0531 | 0.4460 ± 0.1332 | 0.3365 ± 0.1334 |
| PJ33 | 15 | 13 | 0.3604 ± 0.2288 | 0.2192 ± 0.1937 | 0.2822 ± 0.0787 |
| PJ34 | 15 | 14 | 0.5529 ± 0.2274 | 0.4454 ± 0.1592 | 0.5381 ± 0.1215 |
| PJ36 | 7 | 7 | 0.6799 ± 0.1567 | 0.6403 ± 0.1658 | 0.5671 ± 0.3771 |

### resnet34 · ellipse

| Flyby | Windows | Vortices | A | B | C |
|---|---|---|---|---|---|
| PJ27 | 13 | 10 | 0.4455 ± 0.1261 | 0.4854 ± 0.0784 | 0.4289 ± 0.1508 |
| PJ28 | 5 | 5 | 0.3568 ± 0.1709 | 0.4730 ± 0.2202 | 0.3952 ± 0.1661 |
| PJ29 | 7 | 8 | 0.4366 ± 0.1060 | 0.4950 ± 0.2563 | 0.4757 ± 0.0582 |
| PJ30 | 3 | 2 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 8 | 6 | 0.6728 ± 0.1836 | 0.4936 ± 0.4261 | 0.7123 ± 0.0586 |
| PJ32 | 8 | 7 | 0.4262 ± 0.0531 | 0.4460 ± 0.1332 | 0.2719 ± 0.1821 |
| PJ33 | 15 | 13 | 0.2524 ± 0.1362 | 0.2801 ± 0.1869 | 0.2761 ± 0.1810 |
| PJ34 | 15 | 14 | 0.4784 ± 0.2035 | 0.4109 ± 0.1234 | 0.6630 ± 0.1962 |
| PJ36 | 7 | 7 | 0.4558 ± 0.2835 | 0.4810 ± 0.3105 | 0.5711 ± 0.2277 |

### convnext_tiny · box

| Flyby | Windows | Vortices | A | B | C |
|---|---|---|---|---|---|
| PJ27 | 13 | 10 | 0.7528 ± 0.2084 | 0.8548 ± 0.0498 | 0.7603 ± 0.1418 |
| PJ28 | 5 | 5 | 0.7855 ± 0.2232 | 0.8680 ± 0.2287 | 0.6832 ± 0.0792 |
| PJ29 | 7 | 8 | 0.6559 ± 0.2537 | 0.4811 ± 0.2397 | 0.6947 ± 0.1404 |
| PJ30 | 3 | 2 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 8 | 6 | 0.9439 ± 0.0972 | 0.8317 ± 0.1683 | 0.8878 ± 0.1944 |
| PJ32 | 8 | 7 | 0.5047 ± 0.1749 | 0.4183 ± 0.2191 | 0.6624 ± 0.0442 |
| PJ33 | 15 | 13 | 0.7117 ± 0.0322 | 0.6008 ± 0.1021 | 0.7504 ± 0.0978 |
| PJ34 | 15 | 14 | 0.5704 ± 0.1283 | 0.6238 ± 0.1223 | 0.6459 ± 0.1732 |
| PJ36 | 7 | 7 | 0.7977 ± 0.0620 | 0.6991 ± 0.2636 | 0.7638 ± 0.0588 |

### convnext_tiny · ellipse

| Flyby | Windows | Vortices | A | B | C |
|---|---|---|---|---|---|
| PJ27 | 13 | 10 | 0.7585 ± 0.2127 | 0.8020 ± 0.0990 | 0.7844 ± 0.0986 |
| PJ28 | 5 | 5 | 0.5314 ± 0.1405 | 0.5648 ± 0.1703 | 0.3042 ± 0.1408 |
| PJ29 | 7 | 8 | 0.3313 ± 0.2324 | 0.1973 ± 0.1266 | 0.4271 ± 0.2262 |
| PJ30 | 3 | 2 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 | 0.5050 ± 0.0000 |
| PJ31 | 8 | 6 | 0.9439 ± 0.0972 | 0.8878 ± 0.0972 | 0.8603 ± 0.1278 |
| PJ32 | 8 | 7 | 0.5575 ± 0.2562 | 0.4183 ± 0.2191 | 0.5480 ± 0.2184 |
| PJ33 | 15 | 13 | 0.5852 ± 0.0809 | 0.5651 ± 0.0164 | 0.6721 ± 0.0665 |
| PJ34 | 15 | 14 | 0.4178 ± 0.1453 | 0.5757 ± 0.0946 | 0.4341 ± 0.2154 |
| PJ36 | 7 | 7 | 0.6296 ± 0.1043 | 0.5813 ± 0.3492 | 0.6505 ± 0.1569 |

## Strata

Contrast uses valid methane core-minus-ring medians. Low RGB contrast is determined with each training fold's median core–ring RGB contrast. Size uses training-fold area tertiles. The two lower methane-coverage groups contain zero scored vortices. Detailed [stratified recall and matched geometry](stratified_metrics.csv) and [object records](stratified_objects.csv) accompany the report.

### resnet34 · ellipse recall

| Dimension | Group | Vortices | A | B | C |
|---|---|---|---|---|---|
| coverage | <30% | 0 | — | — | — |
| coverage | 30–70% | 0 | — | — | — |
| coverage | >70% | 72 | 0.4722 | 0.4120 | 0.4259 |
| contrast | Bright CH4 | 16 | 0.4167 | 0.3750 | 0.3542 |
| contrast | Dark CH4 | 17 | 0.3922 | 0.3922 | 0.3725 |
| contrast | Low RGB contrast | 39 | 0.5299 | 0.4359 | 0.4786 |
| size | Small | 23 | 0.3913 | 0.4348 | 0.3913 |
| size | Medium | 24 | 0.4444 | 0.4306 | 0.4306 |
| size | Large | 25 | 0.5733 | 0.3733 | 0.4533 |

### convnext_tiny · ellipse recall

| Dimension | Group | Vortices | A | B | C |
|---|---|---|---|---|---|
| coverage | <30% | 0 | — | — | — |
| coverage | 30–70% | 0 | — | — | — |
| coverage | >70% | 72 | 0.5880 | 0.5972 | 0.6065 |
| contrast | Bright CH4 | 16 | 0.4167 | 0.5000 | 0.4583 |
| contrast | Dark CH4 | 17 | 0.4510 | 0.4706 | 0.5098 |
| contrast | Low RGB contrast | 39 | 0.7179 | 0.6923 | 0.7094 |
| size | Small | 23 | 0.4058 | 0.3768 | 0.4638 |
| size | Medium | 24 | 0.6111 | 0.6250 | 0.5833 |
| size | Large | 25 | 0.7333 | 0.7733 | 0.7600 |

## Training and evaluation audit

Both models use ImageNet-1K weights, 256×256 inputs, and matched A–C features. RGB uses the Stage 1 train-only rendering followed by fixed ImageNet mean and standard deviation. Methane normalization and the RGB-angle regression are fit using each training fold only. Methane and masks use nearest-neighbor resizing. Train augmentation applies independent horizontal and vertical flips plus mild RGB-only brightness/contrast jitter.

The expanded stem applies the original RGB convolution and a separate zero-initialized convolution of the methane weights before summation. The two convolutions preserve the RGB kernel shape. All B/C runs asserted exact step-zero equality on a validation batch and a strictly positive first-backward gradient norm for every added input channel.

Training uses scored pixels for BCE, Dice and center focal losses. Inference partitions score-masked foreground components by center peaks and fits ellipses to the component partitions. It rejects fitted centers outside the score mask. The full fitted ellipse and full partition box are used for matching. Ellipse IoU uses 96-point convex polygons. Orientation differences wrap modulo 180°. Each epoch is scored on validation ellipse AP@50 to select the checkpoint, then validation ellipse F1 selects the confidence cut. Box and ellipse metrics use the same locked cut.

The optimizer used batch 8, 80 epochs, AdamW, backbone LR 1e-4 and head LR 5e-4, five warmup epochs and cosine decay. All 72 checkpoint replays reproduced exact decoded predictions. Checkpoint SHA-256 values and test metrics were verified against saved results during aggregation.

## Presentation gallery

The methane arm is chosen separately for each architecture by mean validation ellipse AP@50. The eight distinct test cases illustrate recovery, false-positive changes, and two failure cases.

![Side-by-side test overlays](test_overlays.png)

| Architecture | Window | Variant | Seed | Recovered | Lost | Δ FP |
|---|---|---|---|---|---|---|
| resnet34 | C006 | B | 0 | 1 | 0 | -1 |
| resnet34 | X0200 | B | 0 | 1 | 0 | -1 |
| resnet34 | X0073 | B | 0 | 1 | 0 | -1 |
| resnet34 | G00084_shifted | B | 1 | 0 | 1 | 3 |
| convnext_tiny | X0068 | B | 0 | 1 | 0 | -2 |
| convnext_tiny | B063 | B | 0 | 1 | 0 | -1 |
| convnext_tiny | X0015 | B | 0 | 1 | 0 | -1 |
| convnext_tiny | X0236 | B | 2 | 0 | 1 | 1 |

