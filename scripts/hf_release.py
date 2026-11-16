#!/usr/bin/env python
"""Upload RSVG-Shift v1.0 (data/release/v1.0: README.md + benchmark/) to the Hugging Face dataset repo.
The images are already in the repo (raw tiles, 2026-10-25) and are not uploaded again.

  python scripts/hf_release.py [--private]     # --private first switches the repo to private
"""
import argparse, os
from huggingface_hub import HfApi
REPO = "HakimAr42/rsvg-shift"
DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "release", "v1.0")
ap = argparse.ArgumentParser(); ap.add_argument("--private", action="store_true"); a = ap.parse_args()
api = HfApi()
if a.private:
    api.update_repo_settings(REPO, repo_type="dataset", private=True)
print("private:", api.dataset_info(REPO).private)
api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=DIR, commit_message="RSVG-Shift v1.0: benchmark annotations and dataset card")
print("uploaded", sorted(os.listdir(os.path.join(DIR, "benchmark"))))
