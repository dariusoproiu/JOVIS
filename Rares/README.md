# Rares: experiments 1, 3 and 4

This folder holds Rares's work on experiments 1, 3 and 4 that is not already in `notebooks/` or in `docs/final_package/`.

The three main notebooks are in [`../notebooks/`](../notebooks/) (`experiment1.ipynb`, `experiment3.ipynb`, `experiment4.ipynb`). They are the full, up-to-date versions with all outputs. The earlier copies in that folder had only their first 33, 44 and 23 cells.

## Contents

| Path | What it is |
|---|---|
| `JunoCam_ML_experiments_1_3_4.pdf` | Full write-up of experiments 1, 3 and 4: what we did, why and how (25 pages, 11 Dec 2026) |
| `colab/experiment1_colab.ipynb` | Colab notebook that trained the experiment 1 box detector (3 seeds) |
| `colab/experiment1_colab_ellipse.ipynb` | Colab notebook that trained the experiment 1 ellipse detector |
| `colab/experiment4_colab.ipynb` | Colab version of the experiment 4 plain U-Net run (seed 0, 10 epochs) |
| `results/experiment1/runs/*/metrics.json` | Training curves and test scores of every experiment 1 run the notebook reads |
| `results/experiment1/diagnostics/` | Test diagnostics (`diagnostics.json`) and the box / ellipse prediction galleries |
| `results/experiment4/filled_windows_summary.csv` | For each of the 565 gap-filling windows: how many pixels were measured, filled by the U-Net, kept from the recorded methane, or guessed |

## Results added after the final package

The tables in `docs/final_package/` were made from the earlier notebook copies. These results are new.

**Experiment 1, vortex detection from colour photos.** The test set has 2,153 scenes and 2,449 vortices from held-out flybys.

| Model | Test AP50 |
|---|---:|
| Box detector, 3 seeds | 0.786 ± 0.009 (0.777, 0.786, 0.795) |
| Ellipse detector, seed 0 | 0.774 (precision 0.843, recall 0.763) |

The notebook also breaks recall down by vortex size and has a picture page of hits and misses.

**Experiment 3, methane from colour photos.** Error is the average absolute difference from the measured methane, on the test set.

| Method | Test error |
|---|---:|
| Colour formula (R, G, B) | 38.85 |
| Colour formula + squared colour terms (R², G², B²) | 38.56 |
| Colour formula + viewing angle | 34.77 |
| **Colour formula + squared terms + viewing angle** | **34.36** |
| Formula + U-Net correction (3 seeds, for comparison) | 34.6 ± 0.4 |

A plain formula with the viewing angle is as good as the U-Net: the angle does most of the work.

**Experiment 4, filling gaps in methane photos.**

1. **Real gaps.** The notebook measures how the error grows with distance from the nearest measured pixel.
2. **Full fill of all 565 windows.** Every pixel gets a value:
   - 78.2 % measured;
   - 11.2 % filled by the U-Net, where all three colours are usable;
   - 10.5 % kept from the recorded methane where there are no colours;
   - 8 pixels in total guessed from their neighbours.

   The filled windows (`.npz`, 23 MB) are not in git; see below.
3. **Two-encoder ("pseudo-Siamese") U-Net.** It has one encoder for colour and one for methane, which meet at the bottom.
   - Test error 17.03 (seed 0). The plain U-Net gets 17.02 ± 0.06 over 3 seeds, so there is no gain.
   - It is slower and has 40 % more parameters.

## Not in git

The repository's `.gitignore` excludes these, so they are shared separately:

- **Model weights:**
  - `exp4_plain_unet_seed0/1/2.pt`;
  - `exp4_two_encoder_unet_seed0.pt`;
  - the experiment 1 `best.pt` / `last.pt` files.
- **Filled windows:** `experiment4_data/filled_windows/*.npz`.
- **Large test prediction files** of experiment 1 (about 20 MB).

The notebooks use absolute paths from Rares's computer (`C:\Users\rares\Desktop\Rospin\...`). Change the path variables at the top of each notebook to run them elsewhere.
