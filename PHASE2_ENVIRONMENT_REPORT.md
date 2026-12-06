# Phase 2 environment report

Date: 2026-11-23

## Outcome

Phase 2 is complete. JOVIS now has a dedicated Linux processing environment,
USGS ISIS, the required common and Juno-specific geometry support data, and a
separate Python scientific-analysis environment. All large installations and
project data are physically stored on D:.

No JunoCam science images were downloaded in this phase. Dataset selection,
EDR/RDR acquisition, metadata indexing, and paired-product generation belong
to the next phase.

## Installed layout

- WSL2 distribution: `JOVIS-Ubuntu` (Ubuntu 24.04 LTS)
- WSL virtual disk: `D:\Work\Development\Tools\WSL\JOVIS-Ubuntu\ext4.vhdx`
- WSL virtual-disk maximum: 100 GB
- Miniforge: `/opt/miniforge3`
- Project: `/mnt/d/Work/Development/ROSPIN/JOVIS`
- ISIS support data: `data/isisdata`

The default WSL user is the unprivileged `jovis` account. Administrative
operations require explicitly selecting root; passwordless sudo was not
enabled.

## Software environments

### `isis`

- Python 3.13.18
- USGS ISIS 10.0.0, build `h1f94ec8_1`
- Verified commands: `junocam2isis`, `spiceinit`, `cam2map`, and `automos`

ISIS variables are stored in the environment activation scripts:

```text
ISISROOT=/opt/miniforge3/envs/isis
ISISDATA=/mnt/d/Work/Development/ROSPIN/JOVIS/data/isisdata
ISISTESTDATA=/mnt/d/Work/Development/ROSPIN/JOVIS/data/isis-testdata
ALESPICEROOT=/mnt/d/Work/Development/ROSPIN/JOVIS/data/ale-data
```

### `jovis`

- Python 3.12.16
- NumPy 2.5.5, Pandas 3.1.1, SciPy 1.18.1
- GDAL 3.13.3, Rasterio 1.5.2, PyProj 3.8.0, GeoPandas 1.2.0
- OpenCV 5.0.0, scikit-image 0.26.0, scikit-learn 1.9.1
- JupyterLab 4.6.6 and pytest 9.2.0
- PyArrow, Xarray, NetCDF4, Dask, Pillow, Matplotlib, and supporting packages

Every major compiled and Python package was imported at runtime. Pytest was
also executed successfully.

## Support-data validation

The installed subset is deliberately smaller than the complete ISIS data
archive. It contains the common base kernel tree plus Juno frame, instrument,
instrument-addendum, and spacecraft-clock kernels needed for JunoCam work.

- Base set: 69 files, 7,006,433,763 bytes
- Juno set: 110 files, 1,610,480 bytes
- Incomplete `.partial` files: 0

The base comparison found 69 matching files and zero differences after applying
the official downloader's exclusions for two `.log` files and one readme. The
Juno local and remote selections both contain exactly 110 objects and
1,610,480 bytes.

Three large base kernels were independently copied through persistent WSL
storage because direct writes to the Windows-mounted project folder became
very slow. Their final project copies matched the verified source copies by
SHA-256:

```text
384647ab7fdc085eb573926a8db6326748518d4ad600d5ca6bdaa06f9c0d7bdc  ura111.bsp
ed64f05431a7da5486f9d00ecff3490213f871c247a293138a798d560fcfdebb  jup310.bsp
db743a63e517f2d0f6597ef84ad116c81aba405d28a91f2da33663e226f1b4bb  nep090.bsp
```

USGS S3 exposed matching sizes but no compatible hashes for these objects.
NASA/JPL NAIF was also checked and exposes copies with the same exact byte
sizes. The installed copies came from the official USGS ISIS S3 remote.

## Storage audit

At completion:

- Project ISIS data: approximately 6.6 GB
- Miniforge tree: approximately 11 GB logical usage
- ISIS environment: approximately 5.6 GB logical usage
- JOVIS analysis environment: approximately 3.0 GB logical usage
- Conda package cache: approximately 9.7 GB logical usage
- WSL virtual-disk file: 18,291,359,744 bytes (about 17.0 GiB)
- D: free space: 545,368,256,512 bytes (about 508 GiB)

Conda environments use hard links into the package cache, so the individual
logical `du` figures overlap and must not be added together. The VHDX file size
is the useful physical-storage figure.

## Reproducibility and verification

- `environment/isis.yml` recreates the ISIS environment.
- `environment/jovis.yml` recreates the analysis environment.
- `PHASE2_QUICKSTART.md` contains day-to-day commands.
- `scripts/verify_phase2.sh` checks exact support-data counts and byte totals,
  rejects partial downloads, exercises ISIS commands, imports analysis
  packages, and runs pytest.

Run the complete local check with:

```powershell
wsl -d JOVIS-Ubuntu -u jovis -- /mnt/d/Work/Development/ROSPIN/JOVIS/scripts/verify_phase2.sh
```

## Known limits

- The machine has an integrated Radeon 780M and no NVIDIA CUDA GPU. The
  installed Phase 2 environment is CPU-oriented.
- PyTorch and project-specific neural-network packages are intentionally not
  installed yet; their exact versions should be chosen when the baseline model
  code is introduced.
- Full ISIS mission data and ISIS test data were intentionally not downloaded.
- No scientific claim can be made from this setup alone. The next phase must
  audit JunoCam products and observation coverage before building a dataset.

