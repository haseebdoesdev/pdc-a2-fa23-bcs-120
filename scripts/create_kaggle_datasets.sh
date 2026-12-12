#!/usr/bin/env bash
# One-time: create the two PRIVATE Kaggle datasets the training kernel reads.
#   <user>/fa23-bcs-120-batches     latest.json (+ the newest data/batch_*.csv after each push)
#   <user>/fa23-bcs-120-checkpoint  model.pt + metrics.json of the model that is currently served
# Starts with placeholders, so the first kernel run is the Part-I "first run".
# Needs the Kaggle token in the environment (KAGGLE_API_TOKEN or ~/.kaggle/access_token).
set -euo pipefail
U=${KAGGLE_USERNAME:-abdulhaseeb266}
T=$(mktemp -d)
mkdir -p "$T/b" "$T/c"
echo '{"batch": "none", "batch_file": "", "model_version": "build-0"}' > "$T/b/latest.json"
echo '{"title": "fa23-bcs-120-batches", "id": "'"$U"'/fa23-bcs-120-batches", "licenses": [{"name": "CC0-1.0"}]}' > "$T/b/dataset-metadata.json"
echo "checkpoint placeholder - model.pt is added by the first deploy" > "$T/c/README.txt"
echo '{"title": "fa23-bcs-120-checkpoint", "id": "'"$U"'/fa23-bcs-120-checkpoint", "licenses": [{"name": "CC0-1.0"}]}' > "$T/c/dataset-metadata.json"
kaggle datasets create -p "$T/b"     # private by default (no --public)
kaggle datasets create -p "$T/c"
rm -rf "$T"
echo "created $U/fa23-bcs-120-batches and $U/fa23-bcs-120-checkpoint"
