#!/usr/bin/env bash
# Stage 4: enhance a single noisy wav with a trained checkpoint.
#
# Usage:
#   scripts/pipeline_infer.sh --checkpoint runs/best.pt --input noisy.wav --output clean.wav
#   scripts/pipeline_infer.sh --checkpoint runs/best.pt --input mic.wav --far-end far.wav \
#       --output clean.wav --device cuda

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG="${REPO_ROOT}/configs/inference.yaml"
CHECKPOINT=""
INPUT=""
OUTPUT=""
FAR_END=""
DEVICE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)     CONFIG="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --input)      INPUT="$2"; shift 2 ;;
        --output)     OUTPUT="$2"; shift 2 ;;
        --far-end)    FAR_END="$2"; shift 2 ;;
        --device)     DEVICE="$2"; shift 2 ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

[[ -n "${CHECKPOINT}" ]] || die "--checkpoint is required"
[[ -f "${CHECKPOINT}" ]] || die "Checkpoint not found: ${CHECKPOINT}"
[[ -n "${INPUT}"      ]] || die "--input is required"
[[ -f "${INPUT}"      ]] || die "Input wav not found: ${INPUT}"
[[ -n "${OUTPUT}"     ]] || die "--output is required"

cd "${REPO_ROOT}"
mkdir -p "$(dirname "${OUTPUT}")"

brand_banner "inference | checkpoint=$(basename "${CHECKPOINT}") | device=${DEVICE:-auto}"

cmd=("${PY}" scripts/infer.py
    --config "${CONFIG}"
    --checkpoint "${CHECKPOINT}"
    --input "${INPUT}"
    --output "${OUTPUT}")
[[ -n "${FAR_END}" ]] && cmd+=(--far-end "${FAR_END}")
[[ -n "${DEVICE}"  ]] && cmd+=(--device "${DEVICE}")

log "Enhancing ${INPUT} -> ${OUTPUT}"
run "${cmd[@]}"
log "Wrote ${OUTPUT}"
