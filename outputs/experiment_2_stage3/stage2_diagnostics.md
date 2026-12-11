# Stage 3 Phase A · Frozen Stage 2 diagnostics

Values are means and sample SDs across seeds 0–2. Intervals are paired flyby-and-seed bootstrap intervals against RGB.

| Architecture | Arm | Target | Metric | Mean ± SD | Paired Δ [95% CI] |
|---|---|---|---|---:|---|
| resnet34 | A | box | ap75 | 0.0194 ± 0.0265 | — |
| resnet34 | A | box | precision | 0.6550 ± 0.0698 | — |
| resnet34 | A | box | recall | 0.5509 ± 0.0642 | — |
| resnet34 | A | box | fp_window | 0.2593 ± 0.0642 | — |
| resnet34 | B | box | ap75 | 0.0194 ± 0.0125 | +0.0000 [-0.0542, +0.0477] |
| resnet34 | B | box | precision | 0.5732 ± 0.1664 | -0.0819 [-0.2349, +0.1162] |
| resnet34 | B | box | recall | 0.4398 ± 0.1391 | -0.1111 [-0.2237, +0.0192] |
| resnet34 | B | box | fp_window | 0.2963 ± 0.1497 | +0.0370 [-0.1620, +0.2619] |
| resnet34 | C | box | ap75 | 0.0127 ± 0.0029 | -0.0066 [-0.0521, +0.0283] |
| resnet34 | C | box | precision | 0.6056 ± 0.1028 | -0.0495 [-0.1825, +0.0812] |
| resnet34 | C | box | recall | 0.4630 ± 0.1197 | -0.0880 [-0.2420, +0.0423] |
| resnet34 | C | box | fp_window | 0.2634 ± 0.0583 | +0.0041 [-0.1245, +0.1581] |
| resnet34 | A | ellipse | ap75 | 0.0249 ± 0.0338 | — |
| resnet34 | A | ellipse | precision | 0.5617 ± 0.0545 | — |
| resnet34 | A | ellipse | recall | 0.4722 ± 0.0481 | — |
| resnet34 | A | ellipse | fp_window | 0.3292 ± 0.0583 | — |
| resnet34 | A | ellipse | ellipse_iou | 0.6364 ± 0.0235 | — |
| resnet34 | A | ellipse | center_px | 3.7057 ± 0.3325 | — |
| resnet34 | A | ellipse | major_pct | 16.6699 ± 1.6457 | — |
| resnet34 | A | ellipse | minor_pct | 15.9930 ± 3.0296 | — |
| resnet34 | A | ellipse | angle_deg | 27.3139 ± 6.5156 | — |
| resnet34 | B | ellipse | ap75 | 0.0157 ± 0.0218 | -0.0092 [-0.0819, +0.0396] |
| resnet34 | B | ellipse | precision | 0.5266 ± 0.1970 | -0.0351 [-0.1852, +0.1418] |
| resnet34 | B | ellipse | recall | 0.4120 ± 0.1759 | -0.0602 [-0.2289, +0.1206] |
| resnet34 | B | ellipse | fp_window | 0.3210 ± 0.1375 | -0.0082 [-0.1784, +0.2071] |
| resnet34 | B | ellipse | ellipse_iou | 0.6379 ± 0.0154 | +0.0015 [-0.0285, +0.0287] |
| resnet34 | B | ellipse | center_px | 3.4588 ± 0.5288 | -0.2469 [-0.8212, +0.2705] |
| resnet34 | B | ellipse | major_pct | 15.0981 ± 1.5100 | -1.5718 [-5.7919, +2.9893] |
| resnet34 | B | ellipse | minor_pct | 16.2775 ± 0.8685 | +0.2845 [-4.7340, +4.8252] |
| resnet34 | B | ellipse | angle_deg | 32.1820 ± 3.8176 | +4.8681 [-5.5759, +16.3923] |
| resnet34 | C | ellipse | ap75 | 0.0236 ± 0.0186 | -0.0013 [-0.0629, +0.0436] |
| resnet34 | C | ellipse | precision | 0.5549 ± 0.1284 | -0.0068 [-0.1262, +0.1375] |
| resnet34 | C | ellipse | recall | 0.4259 ± 0.1349 | -0.0463 [-0.2037, +0.0901] |
| resnet34 | C | ellipse | fp_window | 0.2963 ± 0.0687 | -0.0329 [-0.1684, +0.1065] |
| resnet34 | C | ellipse | ellipse_iou | 0.6259 ± 0.0079 | -0.0105 [-0.0453, +0.0204] |
| resnet34 | C | ellipse | center_px | 3.6661 ± 0.2606 | -0.0397 [-0.5444, +0.4985] |
| resnet34 | C | ellipse | major_pct | 15.4751 ± 1.5111 | -1.1947 [-5.7061, +2.3718] |
| resnet34 | C | ellipse | minor_pct | 16.5345 ± 1.7595 | +0.5415 [-4.6273, +5.0725] |
| resnet34 | C | ellipse | angle_deg | 28.6767 ± 3.7698 | +1.3627 [-6.2109, +8.6177] |
| convnext_tiny | A | box | ap75 | 0.0319 ± 0.0228 | — |
| convnext_tiny | A | box | precision | 0.7751 ± 0.1620 | — |
| convnext_tiny | A | box | recall | 0.6667 ± 0.0722 | — |
| convnext_tiny | A | box | fp_window | 0.1893 ± 0.1685 | — |
| convnext_tiny | B | box | ap75 | 0.0527 ± 0.0105 | +0.0208 [-0.0529, +0.0912] |
| convnext_tiny | B | box | precision | 0.7628 ± 0.1242 | -0.0123 [-0.1806, +0.1476] |
| convnext_tiny | B | box | recall | 0.6481 ± 0.1213 | -0.0185 [-0.1581, +0.1270] |
| convnext_tiny | B | box | fp_window | 0.1770 ± 0.0876 | -0.0123 [-0.1963, +0.1429] |
| convnext_tiny | C | box | ap75 | 0.0455 ± 0.0123 | +0.0136 [-0.0440, +0.0628] |
| convnext_tiny | C | box | precision | 0.8112 ± 0.0753 | +0.0360 [-0.0964, +0.1707] |
| convnext_tiny | C | box | recall | 0.6898 ± 0.0814 | +0.0231 [-0.0648, +0.1290] |
| convnext_tiny | C | box | fp_window | 0.1440 ± 0.0609 | -0.0453 [-0.2077, +0.1045] |
| convnext_tiny | A | ellipse | ap75 | 0.0399 ± 0.0249 | — |
| convnext_tiny | A | ellipse | precision | 0.6847 ± 0.1379 | — |
| convnext_tiny | A | ellipse | recall | 0.5880 ± 0.0350 | — |
| convnext_tiny | A | ellipse | fp_window | 0.2593 ± 0.1614 | — |
| convnext_tiny | A | ellipse | ellipse_iou | 0.6639 ± 0.0159 | — |
| convnext_tiny | A | ellipse | center_px | 3.2805 ± 0.1745 | — |
| convnext_tiny | A | ellipse | major_pct | 15.3991 ± 1.6806 | — |
| convnext_tiny | A | ellipse | minor_pct | 16.4850 ± 2.0484 | — |
| convnext_tiny | A | ellipse | angle_deg | 20.3656 ± 1.7857 | — |
| convnext_tiny | B | ellipse | ap75 | 0.0449 ± 0.0137 | +0.0050 [-0.0389, +0.0643] |
| convnext_tiny | B | ellipse | precision | 0.7042 ± 0.0612 | +0.0195 [-0.1432, +0.1772] |
| convnext_tiny | B | ellipse | recall | 0.5972 ± 0.0636 | +0.0093 [-0.1111, +0.1196] |
| convnext_tiny | B | ellipse | fp_window | 0.2222 ± 0.0428 | -0.0370 [-0.2320, +0.1146] |
| convnext_tiny | B | ellipse | ellipse_iou | 0.6653 ± 0.0148 | +0.0014 [-0.0150, +0.0192] |
| convnext_tiny | B | ellipse | center_px | 3.5065 ± 0.0960 | +0.2260 [-0.2360, +0.7077] |
| convnext_tiny | B | ellipse | major_pct | 15.3993 ± 1.6290 | +0.0002 [-2.2599, +2.8146] |
| convnext_tiny | B | ellipse | minor_pct | 15.6164 ± 1.3514 | -0.8686 [-3.9995, +1.7813] |
| convnext_tiny | B | ellipse | angle_deg | 22.2055 ± 3.1193 | +1.8399 [-5.1728, +10.7988] |
| convnext_tiny | C | ellipse | ap75 | 0.0495 ± 0.0064 | +0.0096 [-0.0311, +0.0762] |
| convnext_tiny | C | ellipse | precision | 0.7149 ± 0.0461 | +0.0302 [-0.1307, +0.1911] |
| convnext_tiny | C | ellipse | recall | 0.6065 ± 0.0350 | +0.0185 [-0.0617, +0.0957] |
| convnext_tiny | C | ellipse | fp_window | 0.2181 ± 0.0583 | -0.0412 [-0.2299, +0.1515] |
| convnext_tiny | C | ellipse | ellipse_iou | 0.6648 ± 0.0018 | +0.0009 [-0.0212, +0.0214] |
| convnext_tiny | C | ellipse | center_px | 3.5439 ± 0.2339 | +0.2634 [-0.1905, +0.7242] |
| convnext_tiny | C | ellipse | major_pct | 15.0516 ± 0.5043 | -0.3475 [-3.3608, +3.2091] |
| convnext_tiny | C | ellipse | minor_pct | 16.0354 ± 0.6863 | -0.4495 [-3.2772, +3.5651] |
| convnext_tiny | C | ellipse | angle_deg | 21.3597 ± 0.5195 | +0.9942 [-4.4628, +6.9171] |

## Contrast and size

| Architecture | Arm | Stratum | Vortices | Box recall | Ellipse recall |
|---|---|---|---:|---:|---:|
| resnet34 | A | Bright CH4 | 16 | 0.4792 ± 0.0955 | 0.4167 ± 0.0361 |
| resnet34 | A | Dark CH4 | 17 | 0.4706 ± 0.1019 | 0.3922 ± 0.1358 |
| resnet34 | A | Low RGB contrast | 39 | 0.6154 ± 0.0925 | 0.5299 ± 0.0824 |
| resnet34 | A | Unavailable | 0 | — | — |
| resnet34 | A | Small | 23 | 0.6087 ± 0.0753 | 0.3913 ± 0.1150 |
| resnet34 | A | Medium | 24 | 0.4861 ± 0.0481 | 0.4444 ± 0.0241 |
| resnet34 | A | Large | 25 | 0.5600 ± 0.2000 | 0.5733 ± 0.2203 |
| resnet34 | B | Bright CH4 | 16 | 0.3542 ± 0.1573 | 0.3750 ± 0.2253 |
| resnet34 | B | Dark CH4 | 17 | 0.4706 ± 0.1765 | 0.3922 ± 0.2066 |
| resnet34 | B | Low RGB contrast | 39 | 0.4615 ± 0.1560 | 0.4359 ± 0.1681 |
| resnet34 | B | Unavailable | 0 | — | — |
| resnet34 | B | Small | 23 | 0.5362 ± 0.1961 | 0.4348 ± 0.1895 |
| resnet34 | B | Medium | 24 | 0.5000 ± 0.0417 | 0.4306 ± 0.0962 |
| resnet34 | B | Large | 25 | 0.2933 ± 0.1804 | 0.3733 ± 0.2663 |
| resnet34 | C | Bright CH4 | 16 | 0.4167 ± 0.0722 | 0.3542 ± 0.0361 |
| resnet34 | C | Dark CH4 | 17 | 0.3922 ± 0.1358 | 0.3725 ± 0.1225 |
| resnet34 | C | Low RGB contrast | 39 | 0.5128 ± 0.1428 | 0.4786 ± 0.2073 |
| resnet34 | C | Unavailable | 0 | — | — |
| resnet34 | C | Small | 23 | 0.5652 ± 0.0753 | 0.3913 ± 0.0000 |
| resnet34 | C | Medium | 24 | 0.4444 ± 0.1339 | 0.4306 ± 0.1463 |
| resnet34 | C | Large | 25 | 0.3867 ± 0.1804 | 0.4533 ± 0.2572 |
| convnext_tiny | A | Bright CH4 | 16 | 0.5000 ± 0.0625 | 0.4167 ± 0.0361 |
| convnext_tiny | A | Dark CH4 | 17 | 0.6275 ± 0.0899 | 0.4510 ± 0.0340 |
| convnext_tiny | A | Low RGB contrast | 39 | 0.7521 ± 0.0900 | 0.7179 ± 0.0513 |
| convnext_tiny | A | Unavailable | 0 | — | — |
| convnext_tiny | A | Small | 23 | 0.6667 ± 0.0664 | 0.4058 ± 0.0502 |
| convnext_tiny | A | Medium | 24 | 0.6528 ± 0.0867 | 0.6111 ± 0.0481 |
| convnext_tiny | A | Large | 25 | 0.6800 ± 0.0693 | 0.7333 ± 0.0231 |
| convnext_tiny | B | Bright CH4 | 16 | 0.6042 ± 0.1573 | 0.5000 ± 0.1083 |
| convnext_tiny | B | Dark CH4 | 17 | 0.5490 ± 0.1480 | 0.4706 ± 0.1556 |
| convnext_tiny | B | Low RGB contrast | 39 | 0.7094 ± 0.1036 | 0.6923 ± 0.0513 |
| convnext_tiny | B | Unavailable | 0 | — | — |
| convnext_tiny | B | Small | 23 | 0.5942 ± 0.1398 | 0.3768 ± 0.0905 |
| convnext_tiny | B | Medium | 24 | 0.6389 ± 0.1049 | 0.6250 ± 0.0722 |
| convnext_tiny | B | Large | 25 | 0.7067 ± 0.1286 | 0.7733 ± 0.0833 |
| convnext_tiny | C | Bright CH4 | 16 | 0.5417 ± 0.1443 | 0.4583 ± 0.0361 |
| convnext_tiny | C | Dark CH4 | 17 | 0.6667 ± 0.1797 | 0.5098 ± 0.0899 |
| convnext_tiny | C | Low RGB contrast | 39 | 0.7607 ± 0.0148 | 0.7094 ± 0.0148 |
| convnext_tiny | C | Unavailable | 0 | — | — |
| convnext_tiny | C | Small | 23 | 0.6957 ± 0.1304 | 0.4638 ± 0.0664 |
| convnext_tiny | C | Medium | 24 | 0.6250 ± 0.1102 | 0.5833 ± 0.0722 |
| convnext_tiny | C | Large | 25 | 0.7467 ± 0.0231 | 0.7600 ± 0.0400 |

## Overlay cases

The gallery used raw methane B, selected by validation AP@50 for each architecture. Each of the six recovery cases gained one matched vortex and removed one or two false positives. On G00084_shifted, methane fragmented a vortex into competing ellipses and added three false positives. On X0236, the methane ellipse missed the IoU match and added one false positive.
