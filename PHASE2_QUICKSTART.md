# Phase 2 environment quick start

The project uses a dedicated WSL2 distribution named `JOVIS-Ubuntu`. Its
virtual disk is stored under `D:\Work\Development\Tools\WSL\JOVIS-Ubuntu`
and is capped at 100 GB. Large project data stays under this repository's
ignored `data/` directory on D:.

## Open the project environment

From PowerShell:

```powershell
wsl -d JOVIS-Ubuntu
cd /mnt/d/Work/Development/ROSPIN/JOVIS
```

Miniforge is installed at `/opt/miniforge3`. There are two isolated
environments:

- `isis`: USGS ISIS 10.0.0 and planetary image-processing tools.
- `jovis`: Python 3.12 scientific, geospatial, image-processing, notebook,
  and test tools.

Run an ISIS command without changing the active shell:

```bash
/opt/miniforge3/bin/conda run -n isis junocam2isis -help
```

Run Python or JupyterLab:

```bash
/opt/miniforge3/bin/conda run -n jovis python --version
/opt/miniforge3/bin/conda run -n jovis jupyter lab --no-browser
```

To activate an environment interactively:

```bash
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate jovis     # or: conda activate isis
```

## Data paths

The ISIS environment is configured with:

```text
ISISDATA=/mnt/d/Work/Development/ROSPIN/JOVIS/data/isisdata
ISISTESTDATA=/mnt/d/Work/Development/ROSPIN/JOVIS/data/isis-testdata
ALESPICEROOT=/mnt/d/Work/Development/ROSPIN/JOVIS/data/ale-data
```

The current support-data installation intentionally contains the common ISIS
kernel tree and the Juno clock/instrument/frame kernels needed for JunoCam.
It does not contain every mission supported by ISIS and does not contain the
JunoCam science-image dataset. Science data selection and downloading belong
to the next project phase.

## Recreate the environments

From inside `JOVIS-Ubuntu`:

```bash
/opt/miniforge3/bin/mamba env create -f environment/isis.yml
/opt/miniforge3/bin/mamba env create -f environment/jovis.yml
```

The YAML files pin the direct package versions installed during Phase 2.
Transitive dependencies are resolved from the listed official channels.

