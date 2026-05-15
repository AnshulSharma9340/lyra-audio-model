#!/usr/bin/env bash
# Stage 3: evaluate a trained checkpoint against held-out manifests.
#
# Usage:
#   scripts/pipeline_eval.sh --checkpoint runs/best.pt
#   scripts/pipeline_eval.sh --checkpoint runs/df_full_v0/last.pt \
#       --clean manifests/clean.jsonl --noise manifests/noise.jsonl \
#       --rir manifests/rir.jsonl --num-examples 500 --output runs/eval.json

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG="${REPO_ROOT}/configs/inference.yaml"
CHECKPOINT=""
CLEAN_MAN="${REPO_ROOT}/manifests/clean.jsonl"
NOISE_MAN="${REPO_ROOT}/manifests/noise.jsonl"
RIR_MAN="${REPO_ROOT}/manifests/rir.jsonl"
NUM_EXAMPLES=200
OUTPUT="${REPO_ROOT}/runs/eval_results.json"
DEVICE=""
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)        CONFIG="$2"; shift 2 ;;
        --checkpoint)    CHECKPOINT="$2"; shift 2 ;;
        --clean)         CLEAN_MAN="$2"; shift 2 ;;
        --noise)         NOISE_MAN="$2"; shift 2 ;;
        --rir)           RIR_MAN="$2"; shift 2 ;;
        --num-examples)  NUM_EXAMPLES="$2"; shift 2 ;;
        --output)        OUTPUT="$2"; shift 2 ;;
        --device)        DEVICE="$2"; shift 2 ;;
        --no-pesq)       EXTRA+=(--no-pesq); shift ;;
        --no-stoi)       EXTRA+=(--no-stoi); shift ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

[[ -n "${CHECKPOINT}" ]] || die "--checkpoint is required"
[[ -f "${CHECKPOINT}" ]] || die "Checkpoint not found: ${CHECKPOINT}"
[[ -s "${CLEAN_MAN}"  ]] || die "Clean manifest missing/empty: ${CLEAN_MAN}"
[[ -s "${NOISE_MAN}"  ]] || die "Noise manifest missing/empty: ${NOISE_MAN}"
cd "${REPO_ROOT}"

cmd=("${PY}" scripts/evaluate.py
    --config "${CONFIG}"
    --checkpoint "${CHECKPOINT}"
    --clean-manifest "${CLEAN_MAN}"
    --noise-manifest "${NOISE_MAN}"
    --num-examples "${NUM_EXAMPLES}"
    --output "${OUTPUT}")
[[ -s "${RIR_MAN}" ]] && cmd+=(--rir-manifest "${RIR_MAN}")
[[ -n "${DEVICE}" ]] && cmd+=(--device "${DEVICE}")
cmd+=("${EXTRA[@]+"${EXTRA[@]}"}")

log "Evaluating ${CHECKPOINT} on ${NUM_EXAMPLES} examples"
run "${cmd[@]}"
log "Results written to ${OUTPUT}"
