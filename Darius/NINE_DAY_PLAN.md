# Nine-day plan

| Days | Work | Evidence to save |
| --- | --- | --- |
| 1–2 | Retry the eight near-time overlapping combinations first. Continue the 6,248 unresolved near-time entries through official PDS and NAIF sources. Prioritize combinations with a verified counterpart, available geometry, and strong expected overlap. Preserve exact product IDs, dates, source hashes and transfer outcomes. | Updated candidate ledger with verified image availability and footprint results. |
| 2–3 | Run native spatial alignment, framelet provenance, saturation, seam masking and noise checks on every newly downloadable overlapping pair. Review each retained window side by side. Keep 180–600 second pairs for a separate sensitivity run. | Matched scene tensors, review sheets and acceptance or exclusion receipts. |
| 2–4 | In parallel, independently verify vortex label placement on near-time RGB imagery, then transfer each label to the measured methane grid. Prioritize well-covered JVH scenes and hold out complete flybys and source exposures. | Confirmed labels with source annotation IDs and measured displacement. |
| 4–5 | Freeze identical labelled scenes, masks and splits for RGB and RGB plus methane. Record counts by flyby, source pair and vortex class. If few paired labels clear review, report the paired run as a pilot and preserve the wider RGB benchmark. | Frozen manifests, overlap checks and split counts. |
| 5–7 | Run the RGB baseline and custom RGB and RGB-plus-methane models on the same scenes. Use comparable settings and report detection results by flyby with example errors. Run the existing reconstruction baseline separately on its fixed validation and test sets. | Training configs, logs, metrics and representative predictions. |
| 8–9 | Rerun the main result from the frozen package. Review false positives, false negatives, timing sensitivity and residual label limitations. Publish the exact dataset and code versions used for the presentation. | Reproducible archive, final figures and results summary. |

The most promising unresolved near-time pairs are listed in [the priority queue](pairs/priority_eight_near_time.csv). The [mission audit](pairs/mission/audit/archive_pair_dispositions.csv) includes candidates that still require geometry and the separate wider-gap queue. Confirm newly available data against official checksums, and preserve the acquisition gap, overlap and pixel audit before admission.

Use [the PDS JunoCam RDR archive](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-3-RDR-L1A-V1.0), [reconstructed Juno SPICE kernels](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JNO-J%2FE%2FSS-SPICE-6-V1.0) and [the JVH catalogue](https://zenodo.org/records/11659728).
