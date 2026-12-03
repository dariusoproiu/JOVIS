# Phase 3 data audit report

Date: 2026-11-23

## Outcome

Phase 3 is complete for the existing orbits 13–36 candidate list.

The catalogue is real and internally consistent: all 101 proposed methane/RGB
pairs resolve to official PDS EDR and RDR products, and every referenced RDR
image payload exists at the byte size declared by its label. This is a **go for
a small Phase 4 processing pilot**, not a go for bulk processing or model
training yet.

The audit proves that the files and metadata are valid. It does not prove that
all images have usable pixels, adequate RGB/methane overlap, low saturation,
or sub-pixel registration after projection. Those require reading image arrays.

## Scope and method

Input:

- `closeup_methane_13_36.csv`
- 101 methane observations in 23 orbits: 13–18 and 20–36
- 101 proposed pairs using 93 unique RGB observations

The reusable auditor `scripts/audit_phase3_catalog.py`:

1. validates the input schema and product identifiers;
2. resolves EDR and RDR labels on the official JPL PDS host;
3. parses product, target, orbit, filter, time, exposure, compression,
   dimensions, bit depth, geometry summary, image size, and MD5 metadata;
4. performs HTTP HEAD checks on unique RDR image payloads without downloading
   their bodies;
5. recomputes pair time gaps from official label times;
6. flags lossy compression, long gaps, and reused RGB partners;
7. writes a pair catalogue, product inventory, and conservative metadata
   shortlist.

Cached labels are stored under ignored `data/phase3/labels/`. Only small
metadata files—not RDR/EDR image arrays—were downloaded.

Official references:

- PDS archive: https://pds-imaging.jpl.nasa.gov/volumes/juno.html
- JunoCam EDR/RDR SIS: https://planetarydata.jpl.nasa.gov/img/data/juno/JNOJNC_0031/DOCUMENT/JUNO_JNC_EDR_RDR_DPSIS.HTM
- JunoCam radiation-damage overview: https://www.missionjuno.swri.edu/news/nasa-shares-how-to-save-camera-370-million-miles-away-near-jupiter

## Catalogue validation results

| Check | Result |
|---|---:|
| Candidate pairs | 101 |
| Validated pairs | **101** |
| Unique methane observations | 101 |
| Unique RGB observations | 93 |
| Unique products checked (EDR + RDR) | 388 |
| Labels returning HTTP 200 | **388/388** |
| Unique RDR payloads returning HTTP 200 | **194/194** |
| RDR payload sizes matching labels | **194/194** |
| Product IDs matching labels | **388/388** |
| Correct target (`JUPITER`) | **388/388** |
| Correct filters | **101 methane + 93 RGB** |
| Pairs whose recomputed time gap matches the CSV | **101/101** |

EDR products are 8-bit stored images; RDR products are 16-bit. All products
carry `SQROOT` in the inherited sample-bit-mode field. The SIS explains that
RDR generation accounts for the EDR companding even though the RDR retains the
mode keyword.

The labels contain image MD5 values, but image bodies were intentionally not
downloaded in Phase 3, so their content MD5 values were not recomputed. HTTP
existence and exact content length were verified.

## What the sensor/product question means

The mentor and the existing project notes describe two different levels:

- Instrument level: RGB and methane filters are bonded to the same CCD.
- Product/observation level: filter code `M` means methane only and `C` means
  the three RGB filters. In this catalogue they are separate observations and
  separate PDS files, acquired 19–152 seconds apart.

Therefore the proposed model still needs two products per sample and geometric
map projection. They cannot be paired by raw pixel coordinates.

## Timing and viewpoint differences

- Gap range: 19.012–152.020 seconds
- Median gap: 90.064 seconds
- Mean gap: 82.269 seconds
- Five pairs exceed 120 seconds
- Mean sub-spacecraft latitude difference: 1.511°
- Maximum latitude difference: 5.770°
- Mean circular longitude difference: 5.587°
- Maximum longitude difference: 13.555°

The viewpoint differences confirm that selecting the nearest RGB observation
is only a candidate-pairing method. ISIS/SPICE projection and measured overlap
are required before a pair becomes a training sample.

Pairs with gaps over 120 seconds:

| Orbit | Methane product | Gap (s) | Description |
|---:|---|---:|---|
| 13 | `JNCR_2018144_13M00033_V01` | 121.180 | PJ13 Hot Spot |
| 13 | `JNCR_2018144_13M00039_V01` | 152.020 | PJ13 South Temperate Belt |
| 21 | `JNCR_2019202_21M00035_V02` | 150.300 | PJ21 Great Red Spot |
| 21 | `JNCR_2019202_21M00038_V02` | 150.457 | PJ21 Great Red Spot |
| 27 | `JNCR_2020154_27M00044_V01` | 120.894 | PJ27 S4 Domain |

These are not automatically unusable, but they should not be first-pilot
choices.

## Geographic bias

Using the methane label's sub-spacecraft latitude as a summary—not an exact
footprint calculation:

| Region | Pairs | Share |
|---|---:|---:|
| North polar (≥ 50°N) | 72 | 71.3% |
| Mid-latitude | 24 | 23.8% |
| South polar (≤ 50°S) | 5 | 5.0% |

The dataset is strongly northern-polar. It cannot support broad claims about
all Jovian latitudes, and overlap with a primarily mid-latitude vortex-label
dataset will be limited.

## Compression and exposure

The official SIS states that Huffman is lossless and Integer Cosine Transform
(ICT) is lossy.

### Compression

| Methane | RGB | Pairs |
|---|---|---:|
| Lossless Huffman | Lossless Huffman | 17 |
| Lossless Huffman | Lossy ICT | 12 |
| Lossy ICT | Lossless Huffman | 23 |
| Lossy ICT | Lossy ICT | 49 |

Totals:

- Methane: 29 lossless, 72 lossy ICT
- RGB: 40 lossless, 61 lossy ICT

Lossy does not mean unusable, but compression artifacts may become a shortcut
for a model and must be represented in QC and evaluation.

### Exposure duration

Methane:

- 73 products at 102.4 ms
- 13 products at 153.6 ms
- 15 products at 204.8 ms

RGB:

- 63 products at 3.2 ms
- 30 products at 9.6 ms
- 4 products at 19.2 ms
- 4 products at 28.8 ms

Long methane exposures make saturation plausible, but exposure metadata cannot
measure actual saturated-pixel percentage.

## Reused RGB partners and independence

Eight RGB products are each reused by two methane observations, so 101 rows do
not represent 101 independent RGB views:

```text
JNCR_2018144_13C00035_V01
JNCR_2018250_15C00015_V01
JNCR_2019202_21C00033_V01
JNCR_2019202_21C00036_V01
JNCR_2019307_23C00014_V01
JNCR_2020048_25C00012_V01
JNCR_2020154_27C00045_V01
JNCR_2020207_28C00012_V01
```

Splits must be grouped by orbit, and reused RGB partners must never cross
training/validation/test boundaries.

## Download-size correction

For the 101-pair catalogue:

- Unique RDR methane payloads: 101 files, 1,446,232,064 bytes
- Unique RDR RGB payloads: 93 files, 4,060,250,112 bytes
- **RDR total: 194 files, 5,506,482,176 bytes (~5.13 GiB)**
- Equivalent EDR total if also downloaded: 2,753,241,088 bytes (~2.56 GiB)

Only RDR should be acquired for the main dataset. Downloading both EDR and RDR
would add storage without helping the calibrated baseline.

Processing intermediates will be much larger than the 5.13 GiB source set, so
Phase 4 must use a small pilot and delete disposable cubes only after final
products are verified.

## Camera anomalies

This catalogue stops at orbit 36. NASA reports that visible radiation-damage
symptoms began around orbit 47 and that by orbit 56 nearly all images were
corrupted. Therefore the known orbit-47–56 degradation does **not** affect this
Phase 3 subset. This does not remove ordinary saturation, banding, compression,
bad-pixel, or pointing risks.

## Metadata shortlist

Priority labels in `phase3_catalog_audit.csv`:

- `A_both_lossless`: 17 pairs
- `B_methane_lossless`: 12 pairs
- `C_methane_lossy`: 72 pairs

`phase3_metadata_shortlist.csv` contains the 12 category-A pairs that also
have a gap ≤ 120 seconds and a non-reused RGB partner.

This shortlist is not a quality verdict. For example, metadata can prioritize
a hot-spot observation that may still be saturated or banded. It is only an
efficient order for pixel-level inspection.

## Go/no-go decision

### Go

- The 101-pair catalogue is valid.
- Calibrated RDR source products exist for every pair.
- The source download is manageable at about 5.13 GiB.
- There are 29 lossless methane observations and 17 fully lossless pairs.
- Known camera radiation damage does not affect orbits 13–36.

### Not yet proven

- usable-pixel percentage per methane image;
- saturation and near-saturation thresholds;
- amount of RGB/methane geographic overlap;
- registration error after projection;
- strip banding and isolated bad-pixel rates;
- number of pairs suitable for vortex-specific analysis;
- final independent sample count after orbit-level splitting.

## Required Phase 4 pilot

Do not process all 101 pairs next. Process a balanced 6-pair pilot:

1. PJ27 Jet N5 (`27M00022`): existing mostly-good reference.
2. PJ27 northern circumpolar cyclones (`27M00014`): existing good reference.
3. Two metadata-shortlisted lossless pairs from different orbits.
4. One PJ13 hot-spot pair as a known poor-quality control.
5. One PJ21 Great Red Spot pair as a known saturation control.

For each pair, Phase 4 must measure saturation, suspicious bright glow,
valid-pixel overlap, projection extent, registration error, banding, and final
disk/time cost. Only after those six pass through the same automated checks
should processing expand to the remaining 95 candidates.

## Produced files

- `phase3_catalog_audit.csv`: one audited row per proposed pair.
- `phase3_product_inventory.csv`: one row per unique EDR/RDR product.
- `phase3_metadata_shortlist.csv`: 12 conservative metadata priorities.
- `scripts/audit_phase3_catalog.py`: reproducible PDS auditor.
- `data/phase3/labels/`: ignored local cache of official labels.

