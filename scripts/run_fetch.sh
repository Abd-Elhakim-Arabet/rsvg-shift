#!/bin/bash
# Fetch all picked tiles; second pass after run_locations.sh finishes picks up the remaining regions (resumable).
cd "$(dirname "$0")/.."
.venv/bin/python scripts/fetch_tiles.py
until grep -q "LOCATIONS ALL DONE" samples/locations/run.log; do sleep 60; done
.venv/bin/python scripts/fetch_tiles.py
echo "FETCH ALL DONE"
