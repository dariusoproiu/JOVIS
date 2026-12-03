#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/Work/Development/ROSPIN/JOVIS/data/phase3b/pilot_pj03
common_bounds=(
  grange=user
  minlat=-54.140383737288 maxlat=4.575726826913
  minlon=-44.634760143231 maxlon=0.810910622101
)

for map in methane red green blue; do
  /opt/miniforge3/bin/conda run -n isis automos \
    fromlist="projected/${map}_projected.lis" \
    mosaic="projected/${map}_map.cub" \
    "${common_bounds[@]}"
done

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
