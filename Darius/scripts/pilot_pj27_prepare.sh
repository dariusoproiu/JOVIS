#!/usr/bin/env bash
set -euo pipefail

work=/mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj27
cd "$work"
ln -sf ../rdr/methane/JNCR_2020154_27M00022_V01.IMG .
ln -sf ../rdr/rgb/JNCR_2020154_27C00023_V01.IMG .

/opt/miniforge3/bin/conda run -n isis junocam2isis \
  from=JNCR_2020154_27M00022_V01.LBL to=methane.cub
/opt/miniforge3/bin/conda run -n isis junocam2isis \
  from=JNCR_2020154_27C00023_V01.LBL to=rgb.cub

spice_list() {
  local list="$1"
  while IFS= read -r cube; do
    /opt/miniforge3/bin/conda run -n isis spiceinit \
      from="$cube" web=yes >/dev/null
  done < "$list"
}

spice_list methane_METHANE.lis &
methane_pid=$!
spice_list rgb_RED.lis &
red_pid=$!
spice_list rgb_GREEN.lis &
green_pid=$!
spice_list rgb_BLUE.lis &
blue_pid=$!
wait "$methane_pid" "$red_pid" "$green_pid" "$blue_pid"
