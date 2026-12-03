#!/usr/bin/env bash
set -euo pipefail

CONDA=/opt/miniforge3/bin/conda
PROJECT=/mnt/d/Work/Development/ROSPIN/JOVIS

test -d "$PROJECT/data/isisdata/base/kernels"
test -d "$PROJECT/data/isisdata/juno/kernels"

base_count=$(find "$PROJECT/data/isisdata/base" -type f | wc -l)
base_bytes=$(find "$PROJECT/data/isisdata/base" -type f -printf '%s\n' | awk '{total += $1} END {printf "%.0f", total}')
juno_count=$(find "$PROJECT/data/isisdata/juno" -type f | wc -l)
juno_bytes=$(find "$PROJECT/data/isisdata/juno" -type f -printf '%s\n' | awk '{total += $1} END {printf "%.0f", total}')

test "$base_count" = 69
test "$base_bytes" = 7006433763
test "$juno_count" = 110
test "$juno_bytes" = 1610480

if find "$PROJECT/data/isisdata" -type f -name '*.partial' -print -quit | grep -q .; then
  echo "ERROR: an ISIS support-data download is incomplete" >&2
  exit 1
fi

"$CONDA" run -n isis junocam2isis -help >/dev/null
"$CONDA" run -n isis spiceinit -help >/dev/null
"$CONDA" run -n isis cam2map -help >/dev/null
"$CONDA" run -n isis automos -help >/dev/null

"$CONDA" run -n jovis python -c \
  'import numpy,pandas,scipy,matplotlib,rasterio,osgeo.gdal,pyproj,shapely,geopandas,skimage,sklearn,cv2,PIL,jupyterlab,yaml,requests,tqdm,pyarrow,xarray,netCDF4,dask'
"$CONDA" run -n jovis pytest --version

echo "Phase 2 environment verification passed."

