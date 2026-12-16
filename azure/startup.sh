#!/usr/bin/env bash
set -euo pipefail
cd "${APP_PATH:-/home/site/wwwroot}"
root=/home/data/papertrail
export PAPERTRAIL_UPLOAD_DIR="$root/uploads"
export PAPERTRAIL_PREBUILT=1 PAPERTRAIL_MAX_ADDED=500
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$PAPERTRAIL_UPLOAD_DIR"
if [[ ! -f "$root/corpus/ready" ]]; then
    mkdir -p "$root/corpus"
    cd "$root"
    expected=$(cat corpus.sha256)
    actual=$(cat part-* | sha256sum | cut -d' ' -f1)
    [[ "$actual" = "$expected" ]] || { echo "Incomplete corpus" >&2; exit 1; }
    cat part-* | tar -xzf - -C corpus
    touch corpus/ready
    cd - >/dev/null
fi
ln -sfn "$root/corpus/index" index
ln -sfn "$root/corpus/data" data
exec python -m uvicorn server:app --app-dir src --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 24
