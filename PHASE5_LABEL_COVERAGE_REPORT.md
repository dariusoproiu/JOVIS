# Phase 5 JVH Label-Coverage Audit

## Result

The label-overlap feasibility gate **PASS** under the current target of at least 2,000 catalogue records across at least 15 perijoves.

| Measure | Result |
|---|---:|
| Verified JVH catalogue records | 14,316 |
| Accepted products in PJ13-PJ36 | 95 |
| Accepted PJ13-PJ36 perijoves | 23 |
| Unique catalogue records with a valid paired-pixel center | 4,487 |
| Perijoves with at least one covered record | 23 |
| Products with at least one covered record | 92 |
| Vortex-product match rows | 9,258 |
| Unique records with a fully valid sampled ellipse | 4,362 |
| Perijoves represented by fully valid ellipses | 23 |
| One-record-per-vortex candidate manifest | 4,362 |
| Authors' reproducible public default filter (whole JSON) | 8,485 |
| Fully contained records after public default filter | 2,665 |
| Perijoves after public default filter | 23 |

## Coordinate handling

- The Zenodo MD5 matches `00cd49280fde93414cf815f35a36b9db`.
- JVH System III longitude is interpreted as positive west and converted to positive east for the ISIS products.
- JVH planetographic latitude is converted to planetocentric latitude using Jupiter's equatorial and polar radii before projection.
- The alternate positive-east diagnostic covers 3,667 records; it is retained as a convention check, not used as the scientific result.
- A center-covered record counts only when its mapped center lands on a pixel valid in all four TIFF bands.
- The strict figure samples 193 points over five concentric rings of the catalogue's angular ellipse and requires every sample to be valid in all four bands.

## Perijove counts

{
  "13": 132,
  "14": 30,
  "15": 61,
  "16": 164,
  "17": 3,
  "18": 8,
  "20": 60,
  "21": 156,
  "22": 204,
  "23": 23,
  "24": 178,
  "25": 293,
  "26": 199,
  "27": 226,
  "28": 284,
  "29": 509,
  "30": 290,
  "31": 342,
  "32": 361,
  "33": 238,
  "34": 230,
  "35": 216,
  "36": 280
}

## Interpretation

This is an aggregate-catalogue coverage audit. It does not yet resolve the documented 14,316-record versus 7,222-paper-sample discrepancy. The match ledger is the input for visual overlay validation; sampled full-ellipse containment is stricter than a center hit but remains a geometric mask test rather than proof that every catalogue label is scientifically correct.

`phase5_unique_full_ellipse_candidates.csv` contains one row per covered catalogue record. When a record appears in multiple products, it selects the valid product where the ellipse spans the greatest pixel area. This prevents overlap duplicates from inflating later datasets.

`phase5_public_filter_full_ellipse_candidates.csv` additionally applies the authors' released `Vortices` defaults: more than four extracts and `sqrt(1 - sigma^2) > 0.7`. That public rule yields 8,485 records in the full Zenodo JSON rather than the paper's 7,222, so it is a reproducible conservative working sample, not a claimed reconstruction of the paper sample. It still passes the project feasibility gate with 2,665 fully contained labels across 23 perijoves.
