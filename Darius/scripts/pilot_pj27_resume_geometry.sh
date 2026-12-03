#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj27

spice_after_problem_framelet() {
  local list="$1"
  tail -n +13 "$list" | while IFS= read -r cube; do
    /opt/miniforge3/bin/conda run -n isis spiceinit \
      from="$cube" web=yes >/dev/null
  done
}

# Framelet 12 in these two channels loops indefinitely in ISIS 10.0.0.
# Preserve it unmodified for provenance, but exclude it from projection.
spice_after_problem_framelet methane_METHANE.lis &
methane_pid=$!
spice_after_problem_framelet rgb_RED.lis &
red_pid=$!
wait "$methane_pid" "$red_pid"
