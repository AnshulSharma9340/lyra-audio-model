#!/usr/bin/env bash
# Stage 5: export a trained checkpoint to ONNX for deployment.
#
# Usage:
#   scripts/pipeline_export.sh --checkpoint runs/best.pt
#   scripts/pipeline_export.sh --checkpoint runs/best.pt --output runs/audio_llm.onnx \
#       --sample-length-s 1.0 --opset 17

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG="${REPO_ROOT}/configs/inference.yaml"
CHECKPOINT=""
OUTPUT="${REPO_ROOT}/runs/audio_llm.onnx"
SAMPLE_LEN=1.0
OPSET=17

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)          CONFIG="$2"; shift 2 ;;
        --checkpoint)      CHECKPOINT="$2"; shift 2 ;;
        --output)          OUTPUT="$2"; shift 2 ;;
        --sample-length-s) SAMPLE_LEN="$2"; shift 2 ;;
        --opset)           OPSET="$2"; shift 2 ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

[[ -n "${CHECKPOINT}" ]] || die "--checkpoint is required"
[[ -f "${CHECKPOINT}" ]] || die "Checkpoint not found: ${CHECKPOINT}"
cd "${REPO_ROOT}"
mkdir -p "$(dirname "${OUTPUT}")"

run "${PY}" scripts/export_onnx.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --output "${OUTPUT}" \
    --sample-length-s "${SAMPLE_LEN}" \
    --opset "${OPSET}"

log "ONNX written to ${OUTPUT}"
