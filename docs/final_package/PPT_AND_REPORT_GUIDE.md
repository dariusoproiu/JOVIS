# JOVIS PowerPoint and report guide

## Headline results

| Experiment | Result for the slide | Evaluation and interpretation |
| --- | --- | --- |
| **1 · RGB detector** | **0.786 ± 0.007 test box AP@50**, with **0.843 ± 0.007 precision**, **0.769 ± 0.007 recall**, and **0.804 ± 0.001 F1**. | Three seeds on the cleaned RGB v10 cohort of 13,429 images. Test comprised 2,153 images and 2,449 labeled vortices from PJ14, PJ24, PJ33 and PJ34. The selected setup used 25 epochs, H/V flips, and cosine learning-rate decay. Precision, recall, and F1 use the validation-selected 0.4 cutoff. Experiment 1 scored axis-aligned boxes. |
| **2 · Stage 2** | Detrended CH₄ led the mean ellipse AP@50 for ConvNeXt-Tiny (**0.5469** versus **0.5437** RGB) and ResNet34 (**0.4431** versus **0.3984** RGB). | Both paired 95% confidence intervals crossed zero. The gap-filled input was evaluated in a separate fixed PJ33/PJ34 comparison because its imputer's training flybys overlap the grouped folds. |
| **2 · Stage 3 and 3B** | Jupiter-pretrained Stage 3 RGB reached **0.7123 ellipse AP@50**. Stage 3B early CH₄ fusion reached the overall best **0.7955 ellipse AP@50** and **0.8382 box AP@50**. | Stage 3B repaired checkpoint selection. Its ellipse gain over Stage 3B RGB was **+0.0078** (95% CI **−0.0003 to +0.0308**). |
| **2 · Stage 4** | Gated DINOv3 led Stage 4 on ellipse AP@50 (**0.7160**, versus **0.6534** RGB). | Its Holm-adjusted permutation p-value was **0.6484**. DOFA and DFormerv2 also ran on the matched folds. |
| **2 · Stage 5** | Gated DINOv3 + Jupiter led the overall box benchmark at **0.9121 box AP@50**. Stage 5 RGB led Stage 5 ellipse scoring at **0.7780 ellipse AP@50**. | The gated box gain over Stage 5 RGB (**0.9085**) was **+0.0036** (95% CI **−0.0360 to +0.0383**). Gated CH₄ ellipse AP@50 was **0.7118**, down **0.0662** from Stage 5 RGB (95% CI **−0.1658 to −0.0033**, permutation p = **0.0156**). All 80 evaluations replayed bit for bit. |
| **2 · Phenotyping** | On **72 vortices**, RGB predicted measured methane contrast with leave-one-flyby-out **R² = 0.7405** and **Spearman ρ = 0.855**. The gallery shows **four** nonoverlapping look-alike pairs with opposite methane contrast. | Within-flyby permutation p ≈ **0.0005** for Spearman ρ. BIC selected one Gaussian component. The contrast is a relative radiance measure. Circulation sense and absolute cloud-top height were outside this analysis. |
| **3 · RGB to methane** | Linear RGB + viewing angle reached **34.8 MAE**. The residual U-Net reached **34.6 ± 0.4 MAE** across three seeds. | 695 aligned windows, with 131 test windows from PJ24, PJ33 and PJ34. MAE is in RDR units on valid measured methane pixels. The angle-aware test error is comparable to typical within-window methane variation (about 39 RDR units). |
| **4 · Methane gap filling** | The eight-channel U-Net reached **17.02 ± 0.06 MAE** across three seeds. RGB-guided fill scored **17.40** and spatial fill **18.74**. | 565 windows overall. Test used 468 synthetic holes across 156 windows from PJ33 and PJ34, scored inside hidden measured pixels. The notebook estimates a **14.5 MAE** sensor-noise floor under its noise assumptions. |

Experiment 2 pools the same **81 windows and 72 vortices from nine flybys** across four flyby-disjoint folds. Jupiter RGB pretraining uses 15 separate flybys. Experiment 1 scores a larger RGB-only cohort. Experiments 3 and 4 have different inputs, test sets, and scored pixels, so their MAEs describe different tasks.

## Tables and reports

| File | Meaning and suggested placement |
| --- | --- |
| [master_benchmark_all_stages.md](tables/master_benchmark_all_stages.md) | Readable Experiment 2 Stages 2–5 comparison, including Stage 3B. Use as the report's main model comparison. |
| [master_benchmark_all_stages.csv](tables/master_benchmark_all_stages.csv) | Spreadsheet form of the same benchmark. Use for the box and ellipse AP@50 comparison charts. |
| [master_stage5.csv](tables/master_stage5.csv) | Stage 5 metrics by arm and paired contrasts against the RGB baseline. Use for Stage 5 chart values and uncertainty. |
| [comparison_vs_stage3b.csv](tables/comparison_vs_stage3b.csv) | Paired Stage 5 comparisons against the Stage 3B early-fusion reference, with confidence intervals and permutation p-values. |
| [stage3b_report.md](tables/stage3b_report.md) | Checkpoint-selection repair, methane checks, and detector and refiner results. Cite this for the best ellipse result. |
| [stage5_report.md](tables/stage5_report.md) | Zero-shot transfer, five-seed fine-tuning, geometry, flyby breakdown, and exact replay audit. Cite this for the best box result. |
| [vortex_phenotypes_table.csv](tables/vortex_phenotypes_table.csv) | One row per annotated vortex, including RGB and methane descriptors and regression residuals. Use for scientific plots and example lookup. |
| [phenotyping_report.md](tables/phenotyping_report.md) | Annulus definition, leave-one-flyby-out regression, mixture selection, and radiance interpretation. |
| [experiment1_summary.csv](tables/experiment1_summary.csv) | Final three-seed detection metrics, including overall and per-flyby box AP@50. |
| [experiment3_summary.csv](tables/experiment3_summary.csv) | Test MAE for the RGB-only and angle-aware baselines and U-Nets. |
| [experiment4_summary.csv](tables/experiment4_summary.csv) | Pooled baseline MAE, three-seed U-Net mean and spread, and per-seed test MAE. |

Full methods and recorded outputs are in the [Experiment 1](../../notebooks/experiment1.ipynb), [Experiment 3](../../notebooks/experiment3.ipynb), and [Experiment 4](../../notebooks/experiment4.ipynb) notebooks. For Experiment 2 report cross-references, use the [original output directories](../../outputs/) alongside the copied reports.

## Figures

| File | Slide-ready caption |
| --- | --- |
| [experiment1_final_training.png](figures/experiment1_final_training.png) | Experiment 1 final training setup, seed 0. Cosine learning rate, training loss, and held-out validation box AP@50 across 25 epochs. |
| [experiment1_three_seed_validation.png](figures/experiment1_three_seed_validation.png) | Experiment 1 validation box AP@50 over 25 epochs for the three seeds of the final setup. |
| [final_presentation_overlays.png](figures/final_presentation_overlays.png) | Experiment 2 Stage 3 qualitative held-out cases illustrating methane recovery, improved localization, ellipse refinement, and failure. The [example ledger](../../outputs/experiment_2_stage3/gallery_examples.csv) records the source windows, folds, and seeds. |
| [rgb_vs_ch4_phenotype_scatter.png](figures/rgb_vs_ch4_phenotype_scatter.png) | RGB-predicted versus measured annulus-normalized methane contrast across the 72 vortices. Predictions are generated with the target flyby held out. |
| [visible_lookalikes_gallery.png](figures/visible_lookalikes_gallery.png) | Four pairs of visually similar vortices with opposite measured methane contrast. |
| [experiment3_rgb_angle_reconstruction_examples.png](figures/experiment3_rgb_angle_reconstruction_examples.png) | Ten held-out windows showing input RGB, measured methane, and linear RGB-plus-angle predictions. Measured and predicted panels share a brightness scale within each row. Crop individual rows for a slide. |
| [experiment4_framelet_strip_1.png](figures/experiment4_framelet_strip_1.png) | Experiment 4 framelet strip test hole, example 1. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
| [experiment4_framelet_strip_2.png](figures/experiment4_framelet_strip_2.png) | Experiment 4 framelet strip test hole, example 2. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
| [experiment4_compact_hole_1.png](figures/experiment4_compact_hole_1.png) | Experiment 4 compact hole test hole, example 1. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
| [experiment4_compact_hole_2.png](figures/experiment4_compact_hole_2.png) | Experiment 4 compact hole test hole, example 2. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
| [experiment4_empirical_gap_1.png](figures/experiment4_empirical_gap_1.png) | Experiment 4 empirical gap test hole, example 1. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
| [experiment4_empirical_gap_2.png](figures/experiment4_empirical_gap_2.png) | Experiment 4 empirical gap test hole, example 2. Panels show RGB, measured methane, spatial fill, RGB-guided fill, and the seed-0 U-Net. The methane panels share one display scale. The yellow outline marks the synthetic hole. |
