#!/usr/bin/env bash
set -euo pipefail

work=/mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj27
cd "$work"
mkdir -p masked projected

grep -v '_0012.cub$' methane_METHANE.lis > methane_valid.lis
grep -v '_0012.cub$' rgb_RED.lis > red_valid.lis
cp rgb_GREEN.lis green_valid.lis
cp rgb_BLUE.lis blue_valid.lis

: > methane_masked.lis
while IFS= read -r cube; do
  output="masked/${cube}"
  /opt/miniforge3/bin/conda run -n isis specpix \
    from="$cube" to="$output" nullmin=30000 nullmax=32767 >/dev/null
  printf '%s\n' "$output" >> methane_masked.lis
done < methane_valid.lis

sort -u methane_masked.lis red_valid.lis green_valid.lis blue_valid.lis \
  -o all_spiced.lis
/opt/miniforge3/bin/conda run -n isis mosrange \
  fromlist=all_spiced.lis to=shared.map projection=Equirectangular \
  onerror=continue londom=180

project_list() {
  local input_list="$1"
  local output_list="$2"
  : > "$output_list"
  while IFS= read -r cube; do
    local stem output
    stem="$(basename "${cube%.cub}")"
    output="projected/map_${stem}.cub"
    if /opt/miniforge3/bin/conda run -n isis cam2map \
      from="$cube" to="$output" map=shared.map \
      pixres=map defaultrange=camera >/dev/null 2>&1; then
      printf '%s\n' "$output" >> "$output_list"
    fi
  done < "$input_list"
  test -s "$output_list"
}

project_list methane_masked.lis projected/methane_projected.lis
project_list red_valid.lis projected/red_projected.lis
project_list green_valid.lis projected/green_projected.lis
project_list blue_valid.lis projected/blue_projected.lis

minimum_latitude="$(/opt/miniforge3/bin/conda run -n isis getkey from=shared.map grpname=Mapping keyword=MinimumLatitude | head -n 1)"
maximum_latitude="$(/opt/miniforge3/bin/conda run -n isis getkey from=shared.map grpname=Mapping keyword=MaximumLatitude | head -n 1)"
minimum_longitude="$(/opt/miniforge3/bin/conda run -n isis getkey from=shared.map grpname=Mapping keyword=MinimumLongitude | head -n 1)"
maximum_longitude="$(/opt/miniforge3/bin/conda run -n isis getkey from=shared.map grpname=Mapping keyword=MaximumLongitude | head -n 1)"
common_bounds=(
  grange=user
  "minlat=$minimum_latitude" "maxlat=$maximum_latitude"
  "minlon=$minimum_longitude" "maxlon=$maximum_longitude"
)

for map in methane red green blue; do
  /opt/miniforge3/bin/conda run -n isis automos \
    fromlist="projected/${map}_projected.lis" \
    mosaic="projected/${map}_map.cub" \
    "${common_bounds[@]}" >/dev/null
done

/opt/miniforge3/bin/conda run -n isis isis2std \
  from=projected/methane_map.cub to=projected/methane_map.png \
  minpercent=1 maxpercent=99 >/dev/null
/opt/miniforge3/bin/conda run -n isis isis2std \
  red=projected/red_map.cub green=projected/green_map.cub \
  blue=projected/blue_map.cub to=projected/rgb_map.png \
  mode=rgb minpercent=1 maxpercent=99 >/dev/null

for list in projected/*_projected.lis; do
  printf '%s %s\n' "$(basename "$list")" "$(wc -l < "$list")"
done
du -sh masked projected
