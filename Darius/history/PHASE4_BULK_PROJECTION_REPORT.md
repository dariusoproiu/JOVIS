# Phase 4 bulk projection and geometry QC

Date started: 2026-11-23 (Europe/Bucharest)

## Current state

Phase 4 is running as a resumable background job over the 170-pair raw-QC
queue produced by Phase 3B. One new pair has completed with `pass`; 169 pairs
were pending when the bulk job started.

This phase does not declare a pair training-ready merely because ISIS can map
it. Every pair must pass common-grid, overlap, and two-estimator registration
gates. Review and failed pairs remain explicit in the status catalogue.

## Pipeline

For each approved RGB/methane pair, the processor:

1. reads the exact pair from `phase3b_training_candidates.csv`;
2. downloads and validates the official PDS RDR labels while reusing the
   already size/MD5-verified RDR payloads;
3. splits methane and RGB products into physical framelets with
   `junocam2isis`;
4. runs `spiceinit web=yes` with per-framelet logs, four bounded workers, and
   hard timeouts;
5. masks calibrated methane values from 30,000 through 32,767 before
   projection, covering the known bright bottom-edge artifact and saturated
   pixels;
6. derives one shared equirectangular map with `mosrange`;
7. projects each usable framelet with camera-footprint allocation;
8. records limb/off-body projection failures instead of hiding them;
9. mosaics methane, red, green, and blue onto identical bounds;
10. measures four-channel overlap and residual RGB/methane translation;
11. exports a tiled, DEFLATE-compressed, four-band Int16 GeoTIFF only for a
    geometry pass; and
12. removes that pair's disposable ISIS work tree only after its final product,
    geometry JSON, status JSON, and logs are safely written.

The output band order is methane, red, green, blue. The methane band is the
physically observed JunoCam 889 nm measurement, not the synthetic FQ889N plane
from the ML-calibration product.

## Geometry gates

A pair receives `pass` only when all of these conditions hold:

- all four mosaics have identical shape, affine transform, and CRS;
- four-channel overlap contains at least 10,000 pixels;
- the overlap covers at least 25% of the valid methane footprint;
- phase-correlation residual translation is at most 2.0 pixels;
- independent ECC residual translation is at most 2.0 pixels; and
- ECC cross-spectral correlation is at least 0.10.

These are conservative dataset gates, not scientific claims. A pair that fails
them is marked `review`; it is not automatically deleted or treated as bad
source data.

## Validation controls

### PJ27 known-good control

- common grid: pass;
- methane overlap: 83.24%;
- phase-correlation shift: 0.00 pixels;
- ECC shift: 0.49 pixels;
- ECC correlation: 0.212;
- outcome: `pass`.

### PJ3 uncertain-registration control

- common grid: pass;
- methane overlap: 73.17%;
- phase-correlation shift: 2.04 pixels;
- ECC shift: 28.28 pixels;
- ECC correlation: 0.025;
- outcome: `review`.

The strengthened gate therefore preserves the previous known-good/known-review
distinction.

### First new end-to-end pair

Pair:

`JNCR_2017192_07M00052_V02__JNCR_2017192_07C00051_V02`

Results:

- 104/104 framelets completed SPICE initialization;
- 17 methane, 17 red, 16 green, and 16 blue framelets projected;
- excluded strips were contiguous limb/off-body framelets whose ISIS error was
  `Angle cannot be a non-Null special pixel`;
- methane overlap: 99.82%;
- RGB overlap: 97.15%;
- phase-correlation shift: 0.00 pixels;
- ECC shift: 1.16 pixels;
- ECC correlation: 0.228;
- compact product: 15,130,976 bytes;
- outcome: `pass`.

The initial validation exposed and fixed two batch-only issues: legitimate
off-body framelets must be recorded but cannot be judged by a fixed success
percentage, and ISIS locale warnings must not be parsed as numeric map bounds.

### First live bulk result

The first orbit-1 queue item completed after the background launch:

`JNCR_2016240_01M06165_V01__JNCR_2016240_01C06164_V02`

- methane overlap: 99.63%;
- RGB overlap: 94.22%;
- phase-correlation shift: 12.20 pixels;
- ECC shift: 11.89 pixels;
- ECC correlation: 0.206;
- outcome: `review`.

This is not a processing failure. The large, independently reproduced shift is
exactly the kind of residual misregistration the Phase 4 gate is intended to
keep out of the training-ready set. The runner preserved its metrics, cleaned
its disposable work tree, updated the summary, and advanced to the next pair.

## Outputs

- `scripts/process_phase4_pair.py` — resumable single-pair processor.
- `scripts/measure_phase4_alignment.py` — overlap, registration, gate, and
  compact-product exporter.
- `scripts/run_phase4_bulk.py` — queue runner and summary generator.
- `phase4_summary.json` — current queue counts.
- `phase4_projection_qc.csv` — one summary row per queued pair.
- `data/phase4/status/` — full independent pair status records.
- `data/phase4/products/` — passing compact products and geometry JSON.
- `data/phase4/logs/` — pair and bulk logs.

## Monitoring and restart

The current summary can be read from `phase4_summary.json`. The background log
is `data/phase4/bulk_stdout.log`; errors are in
`data/phase4/bulk_stderr.log`.

The queue is safe to restart. Terminal `pass` and `review` pairs are skipped;
`--retry-failed` retries failed pairs; completed work inside an interrupted pair
is reused when its files and successful per-framelet logs remain present.

```bash
/opt/miniforge3/bin/conda run -n jovis python \
  scripts/run_phase4_bulk.py \
  --project /mnt/d/Work/Development/ROSPIN/JOVIS \
  --workers 4 --retry-failed
```

## Next gate

Do not create train/validation/test patches until this queue finishes and the
review/failure distribution has been inspected. After Phase 4, construct an
orbit-grouped split so no orbit or reused RGB observation can cross partitions.
Only then should the small U-Net alignment/reconstruction baseline begin.
