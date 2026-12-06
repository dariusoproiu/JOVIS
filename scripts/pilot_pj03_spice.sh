#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj03

for list in methane_METHANE.lis rgb_RED.lis rgb_GREEN.lis rgb_BLUE.lis; do
  while IFS= read -r cube; do
    /opt/miniforge3/bin/conda run -n isis spiceinit from="$cube" web=yes
  done < "$list"
done
