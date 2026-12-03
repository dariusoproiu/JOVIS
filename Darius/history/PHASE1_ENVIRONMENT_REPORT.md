# Phase 1 environment and repository report

Date: 2026-11-23 (Europe/Bucharest)

## Outcome

The JOVIS repository is cloned and clean at `D:\Work\Development\ROSPIN\JOVIS`.
The machine can perform data acquisition, ISIS preprocessing, catalogue integration,
alignment validation, and CPU-scale experiments after an isolated Linux toolchain is
installed. It is not currently suitable for the planned GPU training: Windows exposes
only the integrated AMD Radeon 780M and the installed PyTorch build is CPU-only.

No project data or project-specific tools were downloaded during Phase 1.

## Approved storage policy

- Project source, downloaded PDS data, generated cubes, reports, caches, and model
  outputs: `D:\Work\Development\ROSPIN\JOVIS`
- Project-specific AI/software-engineering tools: `D:\Work\Development\Tools`
- IDEs: `D:\Work\Development\IDEs`
- General applications unrelated to development: `D:\Apps`

The D: drive has 569,774,608,384 bytes free (about 530.6 GiB). The intended working
budget for JOVIS is 20 GiB. Intermediate products must therefore use camera-footprint
projection and explicit cleanup/retention rules rather than the existing full-map-per-
framelet method.

## Repository state

- Remote: `https://github.com/dariusoproiu/JOVIS.git`
- Branch: `main`, tracking `origin/main`
- Audited commit: `6a08aec97f69e7116b12a0bba12a6f26844dc206`
- Working tree at clone time: clean
- Tracked content: 15 files, about 56.6 MiB
- No `AGENTS.md` applies to this repository.

Current contents are research notes, the 101-row candidate-pair CSV, and pilot images.
The repository does not yet contain processing scripts, dependency/environment files,
tests, a data manifest schema, a `.gitignore`, scientific cube outputs, or processing
logs. `README.md` is only seven bytes; the substantive project description is in
`jovis.md`.

## Machine inventory

- Computer: Lenovo model 83KA
- CPU: AMD Ryzen 7 8840HS, 8 cores / 16 logical processors
- RAM: 21,249,073,152 bytes (about 19.8 GiB)
- Display adapter: AMD Radeon 780M integrated graphics
- NVIDIA command-line tools: not present
- PyTorch: 2.12.0 CPU build; CUDA unavailable
- Git: 2.53.0.windows.2
- Native Python: 3.14.3 under
  `D:\Work\Development\Tools\Python\Python3.14`
- Docker Desktop: operational, Linux engine 29.4.3
- Docker NVIDIA runtime: registered, but no NVIDIA device is exposed by Windows
- WSL: only the internal `docker-desktop` distribution is installed; no user Ubuntu
  distribution exists
- Conda/Mamba/Micromamba: not installed
- GDAL command-line tools: not installed
- ISIS (`junocam2isis`, `spiceinit`): not installed

The global Python 3.14 installation already contains NumPy, pandas, SciPy, rasterio,
GeoPandas, PyProj, Shapely, OpenCV-adjacent image libraries, Jupyter, scikit-learn, and
CPU PyTorch. It also reports a broken/invalid JupyterLab distribution and unrelated
editable packages. It must not be used as the reproducible JOVIS environment.

## External access verification

- GitHub repository access works.
- The official PDS endpoint for the PJ27 methane pilot label responds successfully.
- The corresponding PJ27 methane RDR image endpoint responds successfully and reports
  a size of 16,875,520 bytes.
- The official ISIS documentation confirms that ISIS does not run natively on Windows;
  a Linux environment is required.

## Recommended Phase 2 environment

Use a dedicated Ubuntu WSL2 distribution stored under a project-tool directory such as:

`D:\Work\Development\Tools\WSL\JOVIS-Ubuntu`

Inside it, install Miniforge/Mamba and a pinned ISIS environment. Keep all project data
on the mounted D: project path. Download only required ISIS base/Juno support data and
use the SPICE web service where reproducibility and availability permit, avoiding the
full multi-mission ISIS data archive.

Maintain a separate pinned Python environment for JOVIS validation and catalogue work.
Python 3.11 or 3.12 is preferred over the machine-wide Python 3.14 installation because
scientific, geospatial, and ML package support is more predictable.

Before installation, Phase 2 must establish the exact ISIS/Conda versions and projected
disk use. No installation should proceed if the combined toolchain plus pilot working
set is expected to exceed the 20 GiB working budget without an explicit retention plan.

## Compute implications

This machine is suitable for:

- PDS index and label processing;
- ISIS framelet projection and mosaicking;
- image-quality and mask generation;
- JVH catalogue integration;
- alignment analysis;
- small CPU baselines.

It is not suitable for efficient training of the proposed multimodal detector. Final
deep-learning training should use the previously described RTX 5060 Ti system or another
CUDA-capable machine. Dataset generation and experiment manifests should remain portable
so that training can move without rebuilding the raw data pipeline.

## Phase 1 decision

Phase 1 passes. The workspace, storage, repository access, PDS access, CPU, and Docker
engine are adequate to proceed. Phase 2 is blocked only on installation approval for an
isolated Linux/ISIS environment under `D:\Work\Development\Tools`; no scientific work is
blocked by missing source data at this stage.

