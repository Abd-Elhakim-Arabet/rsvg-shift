#!/bin/bash
# Run every baseline on the benchmark files, then score and analyse. Resumes (predictions are appended).
# Usage: benchmark/run_baselines.sh <run_name> <gt.jsonl> [more gt.jsonl ...]
# SUBSET=<file> also scores the sentences of a smaller benchmark file (e.g. the --planned export) apart.
# Example (test run, 2026-10-27): benchmark/run_baselines.sh t20 data/benchmark/block_a_original.jsonl data/benchmark/rsvg_shift_sonnet_t20_all.jsonl
set -u
cd "$(dirname "$0")/.."
RUN=$1; shift; GT=("$@"); OUT=data/benchmark/runs/$RUN; mkdir -p $OUT
B=benchmark/baselines; LA=${LA_PYTHON:-$(cd .. && pwd)/o2vg-demo/.venv/bin/python}   # python env of LocateAnything (Eagle)
( .venv-sam3/bin/python $B/run_gdino.py --gt "${GT[@]}" --out $OUT/pred_grounding-dino-base.jsonl --device cuda:0
  .venv/bin/python $B/run_rexomni.py --gt "${GT[@]}" --out $OUT/pred_rex-omni.jsonl --device cuda:0 ) > $OUT/gpu0.log 2>&1 &
( $LA $B/run_locateanything.py --weights base --gt "${GT[@]}" --out $OUT/pred_locateanything-3b.jsonl --device cuda:1
  $LA $B/run_locateanything.py --weights o2vg --gt "${GT[@]}" --out $OUT/pred_o2-vg.jsonl --device cuda:1 ) > $OUT/gpu1.log 2>&1 &
wait
.venv/bin/python benchmark/faults.py --run $OUT --gt "${GT[@]}" ${SUBSET:+--subset $SUBSET}
echo "done $(date +%T)"
