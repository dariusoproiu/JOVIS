# Darius | JOVIS project handoff

**Current handoff:** [December 6 datasets, run commands, and remaining work](phase7_dec06/START_HERE.md). The December 3 notes below are historical.

The main experiment is whole-scene Jovian vortex detection. Compare a custom detector with RGB against the same detector with RGB plus measured JunoCam methane on identical scenes and masks. RGB to measured methane reconstruction is a separate experiment.

## See the pairs

- [Side-by-side image gallery](pairs/README.md)
- [All 125 released source pair IDs](pairs/all_released_source_pairs.csv)
- [148 newly reviewed window locations and measurements](pairs/mission/pair_windows.csv)
- [Eight near-time candidates with sampled overlap awaiting raw verification](pairs/priority_eight_near_time.csv)
- [Full archive search ledger](pairs/mission/audit/archive_pair_dispositions.csv)

The pair index deduplicates exact archive product IDs across the initial, follow-up, and mission releases. One observation pair can produce several windows. A pair's dataset memberships are listed in the final column. The legacy Phase 4B catalogue and its dispositions are under [history](history). The initial paired detection release is a pilot with unresolved independent localization of its transferred labels.

## Current state

- Initial Phase 7 has 19,424 RGB detection scenes and 91 paired detection pilot scenes. The pilot labels require independent localization before a benchmark claim.
- The mission sweep added 69 measured pairs over 148 reviewed windows. It includes 22 near-time pairs and 47 wider-gap sensitivity pairs. No new detection labels passed the independent gate.
- Reconstruction has 754 windows, including 29 added training windows. Validation and test tensors are preserved and the portable training command passed its smoke test.
- The archive census includes 8,762 candidates within 600 seconds. The cached-data sweep pixel-audited 542 newly overlapping combinations. Eight further near-time candidates show sampled overlap, and 6,248 near-time entries still need verified images or pointing before they can be resolved.

## Work and datasets

[Original project notes](history/original/jovis.md), [phase reports and inventories](history), [source scripts](scripts), [environment files](environment), and [nine-day work plan](NINE_DAY_PLAN.md).

The full local JOVIS_DARIUS_HANDOFF_2026-12-03.zip bundles this folder and the three Phase 7 dataset archives. SHA-256 files are in [archive-checksums](archive-checksums). Extract a dataset archive into its own folder and follow its START_HERE.md. The pair gallery and manifests can be read directly on GitHub.
