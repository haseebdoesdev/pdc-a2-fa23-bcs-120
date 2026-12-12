#!/usr/bin/env bash
# Jenkins "Execute shell" build step for FA23-BCS-120 (Freestyle job).
# Retrains the Food-101 model on Kaggle (GPU T4 x2) for every new data/batch_*.csv
# and redeploys the Docker container only if the new model is better.
#
# Credentials (Jenkins -> Credentials, bound in "Build Environment -> Use secret text(s) or file(s)"):
#   KAGGLE_API_TOKEN                 (Secret text: Kaggle API token "KGAT_...", Settings -> API)
#   DOCKERHUB_USER  / DOCKERHUB_TOKEN (Username with password: Docker Hub user + access token)
# Optional env: APP_PORT (8000), APP_URL, KERNEL_TIMEOUT_MIN (40), BOOTSTRAP=1 (Part-I first run)
set -euo pipefail

: "${KAGGLE_API_TOKEN:?missing Kaggle credential}"
KAGGLE_USERNAME=${KAGGLE_USERNAME:-abdulhaseeb266}
: "${DOCKERHUB_USER:?missing Docker Hub credential}" "${DOCKERHUB_TOKEN:?missing Docker Hub credential}"
export KAGGLE_API_TOKEN
cd "${WORKSPACE:-$(git rev-parse --show-toplevel)}"

BOOTSTRAP=${BOOTSTRAP:-0}
BUILD_NUMBER=${BUILD_NUMBER:-0}
VERSION="build-${BUILD_NUMBER}"
ROLL="fa23-bcs-120"
KERNEL="${KAGGLE_USERNAME}/${ROLL}-food101-train"
BATCH_DS="${KAGGLE_USERNAME}/${ROLL}-batches"
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-checkpoint"
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
CONTAINER="food101"
APP_PORT=${APP_PORT:-8000}
APP_URL=${APP_URL:-http://localhost:${APP_PORT}}
KERNEL_TIMEOUT_MIN=${KERNEL_TIMEOUT_MIN:-$([ "$BOOTSTRAP" = 1 ] && echo 150 || echo 40)}
KAGGLE=${KAGGLE_BIN:-kaggle}

step() { echo; echo "==================== $* ===================="; }
json_get() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

dataset_version() {  # current version number of a Kaggle dataset ("" if the CLI can't tell)
    $KAGGLE datasets status "$1" --format "json(current_version_number)" 2>/dev/null |
        python3 -c "import json,sys; print(json.load(sys.stdin)['current_version_number'])" 2>/dev/null || true
}

wait_dataset_ready() {  # $1 = dataset, $2 = version number before the upload
    local ds=$1 before=$2 st ver
    for i in $(seq 1 60); do                       # up to 15 min
        sleep 15
        st=$($KAGGLE datasets status "$ds" 2>&1 | tail -n1 | tr '[:upper:]' '[:lower:]')
        ver=$(dataset_version "$ds")
        echo "  [$i] $ds status=$st version=${ver:-?} (was ${before:-?})"
        if [[ "$st" == *ready* ]] && { [ -z "$before" ] || [ -z "$ver" ] || [ "$ver" -gt "$before" ]; }; then
            return 0
        fi
        [[ "$st" == *error* ]] && { echo "dataset $ds failed to process"; exit 1; }
    done
    echo "timeout waiting for $ds"; exit 1
}

upload_version() {  # $1 = folder with dataset-metadata.json, $2 = dataset id, $3 = message
    local before; before=$(dataset_version "$2")
    $KAGGLE datasets version -p "$1" -m "$3"
    wait_dataset_ready "$2" "$before"
}

# --------------------------------------------------------------------------- 1. new batch?
step "1. Detect new data batch"
git log -1 --format='commit %H%n  %an: %s'
if [ "$BOOTSTRAP" = 1 ]; then
    BATCH_FILE=""; BATCH="none"
    echo "BOOTSTRAP=1 -> first (Part-I) training run, no batch"
else
    BATCH_FILE=""
    if git rev-parse -q --verify HEAD~1 >/dev/null; then
        BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n1 || true)
    fi
    if [ -z "$BATCH_FILE" ]; then
        echo "No batch file added or changed under data/ in the latest commit -> nothing to do."
        exit 0
    fi
    BATCH=$(basename "$BATCH_FILE" .csv)
    echo "New batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") - 1)) rows)"
fi

step "1b. Upload batch as new version of ${BATCH_DS}"
rm -rf .stage out && mkdir -p .stage/batch .stage/ckpt out
[ -n "$BATCH_FILE" ] && cp "$BATCH_FILE" ".stage/batch/${BATCH}.csv"
python3 - "$BATCH" "$VERSION" > .stage/batch/latest.json <<'EOF'
import json, sys
b, v = sys.argv[1], sys.argv[2]
print(json.dumps({"batch": b, "batch_file": f"{b}.csv" if b != "none" else "", "model_version": v}))
EOF
cat .stage/batch/latest.json
printf '{"title": "%s-batches", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$BATCH_DS" \
    > .stage/batch/dataset-metadata.json
upload_version .stage/batch "$BATCH_DS" "${VERSION}: ${BATCH}"

# --------------------------------------------------------------------------- 2. retrain on Kaggle
step "2. Start training kernel ${KERNEL} on GPU T4 x2"
sed -i "s/YOUR_KAGGLE_USERNAME/${KAGGLE_USERNAME}/g" kaggle/kernel-metadata.json
$KAGGLE kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# --------------------------------------------------------------------------- 3. poll status
step "3. Poll kernel status (timeout ${KERNEL_TIMEOUT_MIN} min)"
START=$(date +%s)
sleep 30
while true; do
    ST=$($KAGGLE kernels status "$KERNEL" 2>&1 | tail -n1)
    EL=$(( ($(date +%s) - START) / 60 ))
    echo "  [${EL} min] $ST"
    LST=$(echo "$ST" | tr '[:upper:]' '[:lower:]')
    if [[ "$LST" == *complete* ]]; then break; fi
    if [[ "$LST" == *error* || "$LST" == *cancel* ]]; then
        $KAGGLE kernels output "$KERNEL" -p out --force >/dev/null 2>&1 || true
        tail -n 60 out/*.log 2>/dev/null || true
        echo "Kaggle kernel failed"; exit 1
    fi
    if [ "$EL" -ge "$KERNEL_TIMEOUT_MIN" ]; then echo "Timeout after ${EL} min"; exit 1; fi
    sleep 30
done
echo "Kaggle run time: $(( ($(date +%s) - START) / 60 )) min"

# --------------------------------------------------------------------------- 4. download outputs
step "4. Download model.pt + metrics.json"
$KAGGLE kernels output "$KERNEL" -p out --force
ls -la out
test -s out/model.pt && test -s out/metrics.json
grep -E "GPU count|SPEEDUP|MODE:|epoch .*/" out/*.log 2>/dev/null | tail -n 30 || true
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); m.pop('history',None); print(json.dumps(m,indent=2))" out/metrics.json
GOT_BATCH=$(json_get out/metrics.json trained_on_batch)
if [ "$GOT_BATCH" != "$BATCH" ]; then
    echo "WARNING: kernel trained on '$GOT_BATCH' but expected '$BATCH' (stale dataset version?)"
fi

# --------------------------------------------------------------------------- 5. gate
step "5. Gate: new model vs running app"
NEW_ACC=$(json_get out/metrics.json accuracy)
OLD_ACC=$(curl -sf --max-time 10 "$APP_URL/accuracy" |
          python3 -c "import json,sys; print(float(json.load(sys.stdin)['accuracy']))" 2>/dev/null || echo 0)
echo "new accuracy = $NEW_ACC   running app accuracy = $OLD_ACC"
if ! python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$NEW_ACC" "$OLD_ACC"; then
    echo "model rejected"
    exit 0
fi

step "6. Deploy ${VERSION}"
cp out/model.pt out/metrics.json .stage/ckpt/
printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" \
    > .stage/ckpt/dataset-metadata.json
upload_version .stage/ckpt "$CKPT_DS" "${VERSION}: acc ${NEW_ACC} (${BATCH})"

mkdir -p model && cp out/model.pt out/metrics.json model/
docker build -t "${IMAGE}:latest" -t "${IMAGE}:${VERSION}" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "${IMAGE}:${VERSION}"
docker push "${IMAGE}:latest"
docker logout || true

docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "${APP_PORT}:8000" "${IMAGE}:latest"
for i in $(seq 1 30); do
    sleep 4
    if curl -sf --max-time 5 "$APP_URL/accuracy"; then echo; break; fi
done
docker image prune -f >/dev/null 2>&1 || true
echo "model deployed"
