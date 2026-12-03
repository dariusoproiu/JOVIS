# JOVIS Phase 7 pair-search follow-up

The detection experiment finds Jovian vortices in whole scenes and compares RGB with RGB plus measured JunoCam methane-filter imagery. The original matched detection benchmark remains the reference for that comparison. Here, `detection_wide` contains separately tagged sensitivity views with acquisition gaps of 300–600 seconds. `detection_long` records the release gate for longer gaps. Treat these examples as supplementary views. The source catalogue and the independent localization checks leave uncertainty about pixel-level label placement.

This follow-up covers the 74 Phase 4B accepted pairs outside the PJ13–PJ36 Jovian Vortex Hunter catalogue and the remaining cached same-flyby combinations with independently sampled shared detector coverage. The audit includes a separate sweep of longer-gap pairs where the common catalogue centres were too small for the initial detection resolution gate. Published JunoCam maps and reports identify selected named features outside PJ13–PJ36. That evidence does not provide complete scene-level labels for the native paired windows. The out-of-catalogue reconstruction rows therefore carry no vortex annotation. The original PJ6 raw-saturation quarantine was also projected and checked separately. It supplied no release windows.

The out-of-catalogue audit revalidates the original PDS file checksums, reprojects available methane framelets, and checks spectral alignment against the corresponding RGB projection on two preset grids. The second pass tests RGB channel corrections using disjoint neighboring controls and verifies the corrected channels within the scene. Reconstruction admission uses artifact masks, minimum valid context, a measured high-frequency noise gate, and overlap and source-exposure checks. Retained pixels are measurements. Residual sensor noise and unrecognized artifacts remain possible.

## Final counts

The follow-up added 17 reconstruction training windows from seven RGB?methane pairs. Thirteen windows come from the outside-catalogue sweep and four from longer-gap searches. The reconstruction release has 725 windows. Its training and held-out evaluation entry point passed a smoke test, including scoring on the frozen 12 windows.

One PJ34 detection scene passed the gates as a 300?600-second sensitivity example. No scene from the longer-than-600-second sweep met the detection release gates. The 82 original paired positive overlays remain unconfirmed by independent feature registration to the JVH reference photos.

## Run reconstruction

The archive contains the full follow-up reconstruction dataset, including the original validation and test files byte-for-byte. New admissions are training examples. The storage channel order is methane, red, green, blue. The model receives RGB and uses the methane mask for loss and evaluation.

```powershell
python scripts/train_phase7_reconstruction.py reconstruction runs/reconstruction_followup
```

Look in `reconstruction/summary.json` for the final counts and `audit/reconstruction_decisions.csv` for each candidate disposition. Source checksums, projection results, registration counts, and the second independent label-localization retry are also in `audit`.

## Source scope

This closes the stated cached-source audit. The original PDS inventory also lists image combinations from the documented damage and post-anneal eras. Those combinations lack the equivalent verified shared-coverage and local registration evidence in this release. The PJ39 and PJ41 published maps contain selected feature identifications. Their geographic coverage and annotation scope do not certify every paired window.


- [Official JunoCam archive and RDR specifications](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-3-RDR-L1A-V1.0)
- [Jovian Vortex Hunter catalogue](https://zenodo.org/records/11659728)
- [JunoCam map archive, including selected annotated maps](https://fe-juno-prod.radops.io/junocam/think-tank/maps-archive)
- [Published polar cyclone annotations and observation geometry](https://www.nature.com/articles/nature25491)

- [PJ39 image and feature report](https://britastro.org/section_information_/jupiter-section-overview/results-from-jun0-2022-pj39/junocam-at-pj39)
- [PJ41 image and feature report](https://britastro.org/section_information_/jupiter-section-overview/results-from-jun0-2022-pj39/junocam-at-pj41)
