#!/usr/bin/env bash
set -euo pipefail

work=/mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj03
cd "$work"
mkdir -p projected

sort -u methane_METHANE.lis rgb_RED.lis rgb_GREEN.lis rgb_BLUE.lis -o all_spiced.lis
/opt/miniforge3/bin/conda run -n isis mosrange \
  fromlist=all_spiced.lis to=shared.map projection=Equirectangular \
  onerror=continue londom=180

project_list() {
  local input_list="$1"
  local output_list="$2"
  : > "$output_list"
  while IFS= read -r cube; do
    local stem
    stem="${cube%.cub}"
    local output="projected/map_${stem}.cub"
    if /opt/miniforge3/bin/conda run -n isis cam2map \
      from="$cube" to="$output" map=shared.map \
      pixres=map defaultrange=camera >/dev/null 2>&1; then
      printf '%s\n' "$output" >> "$output_list"
    fi
  done < "$input_list"
  test -s "$output_list"
}

project_list methane_METHANE.lis projected/methane_projected.lis
project_list rgb_RED.lis projected/red_projected.lis
project_list rgb_GREEN.lis projected/green_projected.lis
project_list rgb_BLUE.lis projected/blue_projected.lis

common_bounds=(
  grange=user
  minlat=-54.140383737288 maxlat=4.575726826913
  minlon=-44.634760143231 maxlon=0.810910622101
)
/opt/miniforge3/bin/conda run -n isis automos \
  fromlist=projected/methane_projected.lis mosaic=projected/methane_map.cub \
  "${common_bounds[@]}"
/opt/miniforge3/bin/conda run -n isis automos \
  fromlist=projected/red_projected.lis mosaic=projected/red_map.cub \
  "${common_bounds[@]}"
/opt/miniforge3/bin/conda run -n isis automos \
  fromlist=projected/green_projected.lis mosaic=projected/green_map.cub \
  "${common_bounds[@]}"
/opt/miniforge3/bin/conda run -n isis automos \
  fromlist=projected/blue_projected.lis mosaic=projected/blue_map.cub \
  "${common_bounds[@]}"

/opt/miniforge3/bin/conda run -n isis isis2std \
  from=projected/methane_map.cub to=projected/methane_map.png \
  minpercent=1 maxpercent=99
/opt/miniforge3/bin/conda run -n isis isis2std \
  red=projected/red_map.cub green=projected/green_map.cub \
  blue=projected/blue_map.cub to=projected/rgb_map.png \
  mode=rgb minpercent=1 maxpercent=99

for list in projected/*_projected.lis; do
  printf '%s %s\n' "$(basename "$list")" "$(wc -l < "$list")"
done
du -sh projected
