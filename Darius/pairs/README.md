# Pair gallery

Each sheet places RGB and measured methane side by side. The dark gray areas are quality masks.

## All 125 source pairs

Each sheet shows one representative window per released source pair.

- [Pairs 001?016](all_pairs_gallery/pairs_001_016.jpg)
- [Pairs 017?032](all_pairs_gallery/pairs_017_032.jpg)
- [Pairs 033?048](all_pairs_gallery/pairs_033_048.jpg)
- [Pairs 049?064](all_pairs_gallery/pairs_049_064.jpg)
- [Pairs 065?080](all_pairs_gallery/pairs_065_080.jpg)
- [Pairs 081?096](all_pairs_gallery/pairs_081_096.jpg)
- [Pairs 097?112](all_pairs_gallery/pairs_097_112.jpg)
- [Pairs 113?125](all_pairs_gallery/pairs_113_125.jpg)

## Initial release

- [detection_paired ? test_000](initial/detection_paired/review/test_000.png)
- [detection_paired ? train_000](initial/detection_paired/review/train_000.png)
- [detection_paired ? train_001](initial/detection_paired/review/train_001.png)
- [detection_paired ? train_002](initial/detection_paired/review/train_002.png)
- [detection_paired ? validation_000](initial/detection_paired/review/validation_000.png)
- [reconstruction ? addition_000](initial/reconstruction/review/addition_000.png)
- [reconstruction ? addition_001](initial/reconstruction/review/addition_001.png)

## Followup release

- [detection_wide ? test_000](followup/detection_wide/review/test_000.png)
- [reconstruction ? addition_000](followup/reconstruction/review/addition_000.png)

## Mission release

- [mission ? pairs_000](mission/review/pairs_000.png)
- [mission ? pairs_001](mission/review/pairs_001.png)
- [mission ? pairs_002](mission/review/pairs_002.png)
- [mission ? pairs_003](mission/review/pairs_003.png)
- [mission ? pairs_004](mission/review/pairs_004.png)
- [mission ? pairs_005](mission/review/pairs_005.png)
- [mission ? pairs_006](mission/review/pairs_006.png)
- [mission ? pairs_007](mission/review/pairs_007.png)
- [mission ? pairs_008](mission/review/pairs_008.png)
- [mission ? pairs_009](mission/review/pairs_009.png)

## Dataset manifests

| Release | Dataset | Unique pairs | Rows |
| --- | --- | ---: | ---: |
| initial | [detection_paired](initial/detection_paired/manifest.jsonl) | 20 | 91 |
| initial | [reconstruction](initial/reconstruction/manifest.csv) | 45 | 708 |
| followup | [detection_long](followup/detection_long/manifest.jsonl) | 0 | 0 |
| followup | [detection_wide](followup/detection_wide/manifest.jsonl) | 1 | 1 |
| followup | [reconstruction](followup/reconstruction/manifest.csv) | 52 | 725 |
| mission | [mission_measured](mission/pair_windows.csv) | 69 | 148 |
| mission | [reconstruction](mission/reconstruction/manifest.csv) | 67 | 754 |
