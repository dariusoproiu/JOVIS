# JOVIS data ready for training

| Experiment | Authoritative data directory | Archive |
| --- | --- | --- |
| Full RGB vortex detection | rgb_geometry | JOVIS_TRAINING_DATA_2026-12-05.zip |
| High-agreement ellipse fitting | rgb_precise_consensus | JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip with the original RGB image archive |
| Matched measured RGB and methane | paired_precision | JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip |
| Fill missing methane using RGB and surviving measurements | gap_data | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |
| Detector comparison with measured and estimated channels | gap_data/detector_natural and gap_data/detector_hidden_strip | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |
| Predict methane from RGB alone | rgb_to_methane | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |

Ellipse-level and pixel-level tasks have separate score masks. Keep flyby splits fixed. Every estimated pixel is marked where it is supplied to a detector. Measured inputs and reference truth remain available.

The paired detector comparison supports a pilot with seven held-out vortices. A broader paired detector claim will need an independent expanded test. Genuinely absent pixel values have no measured truth in their source observation.
