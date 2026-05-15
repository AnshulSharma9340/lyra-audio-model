#!/usr/bin/env bash
# Stage 1: download datasets and build training manifests.
#
# Usage:
#   scripts/pipeline_data.sh                         # default: ./data + ./manifests
#   scripts/pipeline_data.sh --data-root /mnt/data --manifests /mnt/manifests
#   scripts/pipeline_data.sh --skip-download         # only rebuild manifests
#   scripts/pipeline_data.sh --bundle starter        # bundle name (only "starter" today)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

DATA_ROOT="${REPO_ROOT}/data"
MANIFEST_DIR="${REPO_ROOT}/manifests"
BUNDLE="starter"
SKIP_DOWNLOAD=0
MIN_DUR=0.5
MAX_DUR=120.0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root)     DATA_ROOT="$2"; shift 2 ;;
        --manifests)     MANIFEST_DIR="$2"; shift 2 ;;
        --bundle)        BUNDLE="$2"; shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --min-duration)  MIN_DUR="$2"; shift 2 ;;
        --max-duration)  MAX_DUR="$2"; shift 2 ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

cd "${REPO_ROOT}"

if [[ "${SKIP_DOWNLOAD}" == "0" ]]; then
    log "Downloading bundle '${BUNDLE}' -> ${DATA_ROOT}"
    run "${PY}" scripts/download_data.py --bundle "${BUNDLE}" --output "${DATA_ROOT}"
else
    log "Skipping download (--skip-download)"
fi

log "Building manifests under ${MANIFEST_DIR}"
run "${PY}" scripts/prepare_data.py \
    --data-root "${DATA_ROOT}" \
    --output "${MANIFEST_DIR}" \
    --min-duration "${MIN_DUR}" \
    --max-duration "${MAX_DUR}"

# Quick sanity report.
for f in clean noise rir aec_far; do
    path="${MANIFEST_DIR}/${f}.jsonl"
    if [[ -s "${path}" ]]; then
        n=$(wc -l < "${path}" | tr -d ' ')
        log "${f}.jsonl: ${n} entries"
    else
        warn "${f}.jsonl is empty or missing — training may fall back to other sources"
    fi
done

log "Data pipeline complete."
