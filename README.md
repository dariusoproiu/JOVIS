# JOVIS

JOVIS detects Jovian vortices in NASA JunoCam imagery, evaluates whether measured 889 nm methane helps detection and ellipse fitting, and benchmarks two ways to estimate methane where measurements are unavailable.

Start with the [PowerPoint and report guide](docs/final_package/PPT_AND_REPORT_GUIDE.md). It links the final tables and figures, explains the evaluation cohorts, and gives captions for the presentation.

## Final results summary

| Experiment | Task | Headline result |
| --- | --- | --- |
| 1 | RGB-only vortex detection | **0.786 ± 0.007 box AP@50** across three seeds on 2,153 images from four held-out flybys. |
| 2 | Matched RGB versus RGB + measured CH₄ | **0.9121 box AP@50** with Stage 5 gated DINOv3 + Jupiter pretraining. **0.7955 ellipse AP@50** with Stage 3B ImageNet-initialized ConvNeXt-Tiny + Jupiter pretraining and early CH₄ fusion. The Stage 5 box gain over RGB was +0.0036 (95% CI −0.0360 to +0.0383). |
| 2 | Measured-methane phenotyping | Leave-one-flyby-out RGB regression **R² = 0.7405** over 72 vortices, with **four** visually matched pairs showing opposite measured methane contrast. |
| 3 | RGB-based methane estimation | **34.8 MAE** in JunoCam RDR units for the RGB linear formula with viewing angle. The residual U-Net reached **34.6 ± 0.4 MAE** across three seeds. |
| 4 | Methane gap filling | **17.02 ± 0.06 MAE** in RDR units for the RGB + surrounding-methane U-Net across three seeds on 468 synthetic test holes. |

## Repository structure

| Path | Contents |
| --- | --- |
| [scripts/](scripts/) | Python implementation and command-line entry points for preparation, training, scoring, and analysis. This checkout keeps source code here. |
| [notebooks/](notebooks/) | Executed Experiment 1, 3, and 4 notebooks with their recorded outputs. |
| [outputs/](outputs/) | Lightweight Experiment 2 reports, metrics, figures, and provenance. |
| [docs/final_package/](docs/final_package/) | Presentation figures, report tables, and captions. |
| [Darius/phase7_dec06/](Darius/phase7_dec06/START_HERE.md) | Dataset transfer, archive checksum, and input layout. |

## Reproducibility

Experiment 2 grouped evaluation holds out complete flybys in four folds. All models in the matched benchmark share 81 windows and 72 vortices across nine flybys. Jupiter RGB pretraining uses 15 separate flybys (PJ13–26 and PJ35) outside the Experiment 2 cohort. Preprocessing is fitted on each fold's training data. Stage 5 replay reproduced test logits bit for bit after checkpoint reload for all 80 evaluations. See the [benchmark](outputs/experiment_2_stage5_dinov3_jupiter/master_benchmark_all_stages.md), [Stage 5 protocol](outputs/experiment_2_stage5_dinov3_jupiter/report.md), [DINOv3 checkpoint provenance](outputs/experiment_2_stage5_dinov3_jupiter/dinov3_provenance.json), and [Stage 4 upstream provenance](outputs/experiment_2_stage4_foundation/upstream_provenance.json).

The [Phase 7 transfer guide](Darius/phase7_dec06/START_HERE.md) covers the dataset archive needed to rerun training. Configure the dataset and checkpoint paths for your machine before running the scripts or notebooks. Experiment 1 and Experiments 3–4 use their own documented held-out splits.

## Data and model citations

- NASA/JPL and the Juno mission team, JunoCam calibrated imagery. Hansen et al., *Junocam: Juno's Outreach Camera* (2017). [Instrument paper](https://link.springer.com/article/10.1007/s11214-014-0079-x) · [NASA PDS JunoCam calibrated archive](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-3-RDR-L1A-V1.0)
- Sankar et al., *Jovian Vortex Hunter: A Citizen Science Project to Study Jupiter’s Vortices* (2024). Thanks to the Zooniverse volunteers who supplied the vortex annotations. [Paper](https://iopscience.iop.org/article/10.3847/PSJ/ad6e75) · [Vortex catalog](https://zenodo.org/records/11659728)
- Siméoni et al., Meta AI Research (FAIR) and collaborators, *DINOv3* (2025). JOVIS used the LVD-1689M ConvNeXt-Tiny checkpoint packaged by Ross Wightman's PyTorch Image Models library. [Paper](https://arxiv.org/abs/2508.10104) · [Meta implementation](https://github.com/facebookresearch/dinov3) · [timm](https://github.com/huggingface/pytorch-image-models) · [Checkpoint](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m)
- Xiong et al., *Neural Plasticity-Inspired Foundation Model for Observing the Earth Crossing Modalities* (2024). Stage 4 used DOFA-Base/16 via TorchGeo. [Paper](https://arxiv.org/abs/2403.15356v1) · [DOFA](https://github.com/zhu-xlab/DOFA) · [TorchGeo](https://github.com/microsoft/torchgeo)
- Yin et al., *DFormerv2: Geometry Self-Attention for RGBD Semantic Segmentation* (2025). Stage 4 adapted DFormerv2-S to test a methane-derived proxy input. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_DFormerv2_Geometry_Self-Attention_for_RGBD_Semantic_Segmentation_CVPR_2025_paper.pdf) · [Implementation](https://github.com/VCIP-RGBD/DFormer)
