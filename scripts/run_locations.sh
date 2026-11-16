#!/bin/bash
# Run osm_locations.py on every regional extract (waits for downloads). Quota ~4k tiles, ~1k per source.
cd "$(dirname "$0")/.."
O=dataset/osm
while read src n region; do
  until [ -f $O/$region.osm.pbf ]; do sleep 30; done
  .venv/bin/python scripts/osm_locations.py $O/$region.osm.pbf --source $src --n $n
done <<LIST
pdok 350 groningen
ign 350 haute-normandie
pdok 350 noord-holland
pdok 350 zuid-holland
ign 350 ile-de-france
naip 500 washington
naip 500 illinois
ign 350 provence-alpes-cote-d-azur
swisstopo 1000 switzerland
LIST
echo "LOCATIONS ALL DONE"
