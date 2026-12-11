# Stage 1 and Track 1A schedule diagnostic

The original Stage 1 tables, paired intervals, and stratified breakdown are in [stage1_report.md](stage1_report.md).

## Epoch-zero and 60-epoch warm start

Both use the fixed PJ33/PJ34 test set and identical paired RGB stretch. Zero-shot confidence was selected on PJ31. The 60-epoch runs used five epochs of linear warmup followed by cosine decay, and exact checkpoint replay.

| Variant | AP@50 | AP@50:95 | F1 | Precision | Recall | FP/window |
|---|---|---|---|---|---|---|
| Epoch zero RGB | 0.3609 | 0.1118 | 0.3934 | 0.3529 | 0.4444 | 0.7333 |
| A | 0.3631 ± 0.0826 | 0.1144 ± 0.0222 | 0.3461 ± 0.0973 | 0.6210 ± 0.0953 | 0.2593 ± 0.1283 | 0.1667 ± 0.1453 |
| B | 0.3839 ± 0.0414 | 0.1170 ± 0.0195 | 0.3276 ± 0.1274 | 0.5373 ± 0.0945 | 0.2716 ± 0.1670 | 0.2556 ± 0.2457 |
| C | 0.3028 ± 0.0257 | 0.0961 ± 0.0231 | 0.3456 ± 0.0350 | 0.4434 ± 0.1356 | 0.3086 ± 0.0932 | 0.4111 ± 0.2546 |

| Variant | Seed | Extra-channel gradient L2 |
|---|---|---|
| B | 0 | 6.6346, 5.1951 |
| B | 1 | 17.6956, 17.2247 |
| B | 2 | 9.5293, 9.6225 |
| C | 0 | 17.3030, 8.0217, 5.2571 |
| C | 1 | 18.3854, 18.5764, 14.6970 |
| C | 2 | 21.6021, 13.7248, 14.9348 |

