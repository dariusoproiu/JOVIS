#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj03

spice_list() {
  local list="$1"
  while IFS= read -r cube; do
    /opt/miniforge3/bin/conda run -n isis spiceinit from="$cube" web=yes >/dev/null
  done < "$list"
}

spice_list rgb_RED.lis &
red_pid=$!
spice_list rgb_GREEN.lis &
green_pid=$!
spice_list rgb_BLUE.lis &
blue_pid=$!

wait "$red_pid" "$green_pid" "$blue_pid"
