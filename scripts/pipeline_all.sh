#!/usr/bin/env bash
# End-to-end orchestrator: setup -> data -> train -> eval -> export.
# Skip stages with --skip-{setup,data,train,eval,export}, or pick a single
# stage with --only {setup|data|train|eval|export}.
#
# Usage:
#   scripts/pipeline_all.sh                                 # full run
#   scripts/pipeline_all.sh --skip-setup --skip-data        # train+eval+export only
#   scripts/pipeline_all.sh --only train                    # train only
#   scripts/pipeline_all.sh --device cuda --resume          # forwarded to train
#   scripts/pipeline_all.sh --checkpoint runs/best.pt       # eval/export use this

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

DO_SETUP=1; DO_DATA=1; DO_TRAIN=1; DO_EVAL=1; DO_EXPORT=1
ONLY=""
TRAIN_CONFIG="${REPO_ROOT}/configs/training.yaml"
INFER_CONFIG="${REPO_ROOT}/configs/inference.yaml"
DEVICE=""
RESUME=0
CHECKPOINT=""
NUM_EVAL=200
ONNX_OUT="${REPO_ROOT}/runs/audio_llm.onnx"
EVAL_OUT="${REPO_ROOT}/runs/eval_results.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-setup)  DO_SETUP=0;  shift ;;
        --skip-data)   DO_DATA=0;   shift ;;
        --skip-train)  DO_TRAIN=0;  shift ;;
        --skip-eval)   DO_EVAL=0;   shift ;;
        --skip-export) DO_EXPORT=0; shift ;;
        --only)        ONLY="$2";   shift 2 ;;
        --train-config) TRAIN_CONFIG="$2"; shift 2 ;;
        --infer-config) INFER_CONFIG="$2"; shift 2 ;;
        --device)      DEVICE="$2"; shift 2 ;;
        --resume)      RESUME=1;    shift ;;
        --checkpoint)  CHECKPOINT="$2"; shift 2 ;;
        --num-eval)    NUM_EVAL="$2"; shift 2 ;;
        --onnx-output) ONNX_OUT="$2"; shift 2 ;;
        --eval-output) EVAL_OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

if [[ -n "${ONLY}" ]]; then
    DO_SETUP=0; DO_DATA=0; DO_TRAIN=0; DO_EVAL=0; DO_EXPORT=0
    case "${ONLY}" in
        setup)  DO_SETUP=1 ;;
        data)   DO_DATA=1 ;;
        train)  DO_TRAIN=1 ;;
        eval)   DO_EVAL=1 ;;
        export) DO_EXPORT=1 ;;
        *) die "--only must be one of setup|data|train|eval|export (got '${ONLY}')" ;;
    esac
fi

# Resolve a checkpoint for eval/export if the caller didn't pass one.
resolve_checkpoint() {
    if [[ -n "${CHECKPOINT}" ]]; then return; fi
    for candidate in \
        "${REPO_ROOT}/runs/best.pt" \
        "${REPO_ROOT}/runs/last.pt"; do
        if [[ -f "${candidate}" ]]; then CHECKPOINT="${candidate}"; return; fi
    done
    # Fallback: most-recent .pt anywhere under runs/.
    if compgen -G "${REPO_ROOT}/runs/**/*.pt" > /dev/null 2>&1; then
        CHECKPOINT="$(ls -t "${REPO_ROOT}"/runs/**/*.pt 2>/dev/null | head -n1 || true)"
    fi
    if [[ -z "${CHECKPOINT}" ]]; then
        if compgen -G "${REPO_ROOT}/runs/*.pt" > /dev/null 2>&1; then
            CHECKPOINT="$(ls -t "${REPO_ROOT}"/runs/*.pt | head -n1)"
        fi
    fi
    [[ -n "${CHECKPOINT}" ]] || die "No checkpoint found under runs/ — pass --checkpoint"
    log "Using checkpoint: ${CHECKPOINT}"
}

start_ts=$(date +%s)

if [[ "${DO_SETUP}" == "1" ]]; then
    log "=== STAGE 1/5: setup ==="
    "${SCRIPT_DIR}/setup.sh"
fi

if [[ "${DO_DATA}" == "1" ]]; then
    log "=== STAGE 2/5: data ==="
    "${SCRIPT_DIR}/pipeline_data.sh"
fi

if [[ "${DO_TRAIN}" == "1" ]]; then
    log "=== STAGE 3/5: train ==="
    train_args=(--config "${TRAIN_CONFIG}")
    [[ -n "${DEVICE}" ]] && train_args+=(--device "${DEVICE}")
    [[ "${RESUME}" == "1" ]] && train_args+=(--resume)
    "${SCRIPT_DIR}/pipeline_train.sh" "${train_args[@]}"
fi

if [[ "${DO_EVAL}" == "1" ]]; then
    log "=== STAGE 4/5: eval ==="
    resolve_checkpoint
    eval_args=(--config "${INFER_CONFIG}"
        --checkpoint "${CHECKPOINT}"
        --num-examples "${NUM_EVAL}"
        --output "${EVAL_OUT}")
    [[ -n "${DEVICE}" ]] && eval_args+=(--device "${DEVICE}")
    "${SCRIPT_DIR}/pipeline_eval.sh" "${eval_args[@]}"
fi

if [[ "${DO_EXPORT}" == "1" ]]; then
    log "=== STAGE 5/5: export ==="
    resolve_checkpoint
    "${SCRIPT_DIR}/pipeline_export.sh" \
        --config "${INFER_CONFIG}" \
        --checkpoint "${CHECKPOINT}" \
        --output "${ONNX_OUT}"
fi

end_ts=$(date +%s)
log "Pipeline complete in $((end_ts - start_ts))s"
