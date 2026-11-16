#!/bin/bash
# Download the public RSVG model weights used by benchmark/rsvg_models (smallest first). Resumable: re-run to continue.
PFE=${RSVG_WORKSPACE:-$(cd "$(dirname "$0")/../../.." && pwd)}   # folder holding dataset/, rsvg-weights/ (default: next to the repo)
GD=${GD:-gdown}; HF=${HF:-hf}; MS=${MS:-modelscope}                # tools; override with full paths if not on PATH
W=$PFE/rsvg-weights
mkdir -p $W/{lpqr_dvg,lqvg,o2vg_dior_r_rsvg,geoground,earthdial,geochat}
echo "== LPQR-DVG $(date)"; $GD --folder https://drive.google.com/drive/folders/1lwr0_RVTPPqzh_KJVnuI4494idHhwnby -O $W/lpqr_dvg --continue
echo "== LQVG $(date)";     gdown --folder https://drive.google.com/drive/folders/1uC9TAPOwiIbHcee6hSO_3b2Mwr-zDGtg -O $W/lqvg --continue
echo "== O2-VG $(date)";    $MS download --model wokaikaixinxin/LocateAnything-3B-O2-VG --include 'dior_r_rsvg_lr4e-5_grad_acc16_ep2/*' --local_dir $W/o2vg_dior_r_rsvg
echo "== GeoGround $(date)"; $HF download erenzhou/GeoGround --local-dir $W/geoground
echo "== EarthDial $(date)"; $HF download akshaydudhane/EarthDial_4B_RGB --local-dir $W/earthdial
echo "== GeoChat $(date)";   $HF download MBZUAI/geochat-7B --local-dir $W/geochat
echo "ALLDONE $(date)"
# refGeo test metadata (exact prompts + modified test sets) and AVVG images, used by datasets.py
mkdir -p $PFE/dataset/refgeo
echo "== refGeo $(date)"; $HF download erenzhou/refGeo --repo-type dataset --include 'refGeo/metainfo/*_test.jsonl' 'refGeo/images/avvg.zip' --local-dir $PFE/dataset/refgeo
echo "ALLDONE2 $(date)"
