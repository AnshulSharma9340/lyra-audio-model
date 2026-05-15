#!/usr/bin/env bash
# End-to-end SMOKE pipeline using synthetic data and a tiny config.
# Designed to fit in 4 GB VRAM (RTX 2050) and run in ~minutes.
#
# Stages:
#   1. generate synthetic clean/noise/rir wavs
#   2. build manifests
#   3. train 1 mini-epoch
#   4. evaluate on a handful of examples (no PESQ/STOI deps)
#   5. enhance one synthetic noisy wav
#   6. export ONNX
#
# Usage:
#   scripts/pipeline_smoke.sh                 # default: cuda if available
#   scripts/pipeline_smoke.sh --device cpu
#   scripts/pipeline_smoke.sh --skip-export   # skip ONNX (no onnx package installed)
#   scripts/pipeline_smoke.sh --clean         # delete data_smoke/ manifests_smoke/ runs_smoke/

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG="${REPO_ROOT}/configs/smoke.yaml"
DATA_ROOT="${REPO_ROOT}/data_smoke"
MANIFEST_DIR="${REPO_ROOT}/manifests_smoke"
RUN_DIR="${REPO_ROOT}/runs_smoke"
DEVICE=""
SKIP_EXPORT=0
DO_CLEAN=0
NUM_EVAL=8

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)        CONFIG="$2"; shift 2 ;;
        --device)        DEVICE="$2"; shift 2 ;;
        --num-eval)      NUM_EVAL="$2"; shift 2 ;;
        --skip-export)   SKIP_EXPORT=1; shift ;;
        --clean)         DO_CLEAN=1; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

cd "${REPO_ROOT}"

if [[ "${DO_CLEAN}" == "1" ]]; then
    log "Cleaning ${DATA_ROOT} ${MANIFEST_DIR} ${RUN_DIR}"
    rm -rf "${DATA_ROOT}" "${MANIFEST_DIR}" "${RUN_DIR}"
    log "Done."
    exit 0
fi

[[ -f "${CONFIG}" ]] || die "Config not found: ${CONFIG}"

brand_banner "smoke pipeline | config=$(basename "${CONFIG}") | device=${DEVICE:-auto}"
start_ts=$(date +%s)

# ---------- 1. synth data --------------------------------------------------
log "=== STAGE 1/6: generate synthetic data ==="
run "${PY}" scripts/generate_synth_data.py \
    --output "${DATA_ROOT}" \
    --sample-rate 16000 \
    --n-clean 12 --n-noise 6 --n-rir 4 \
    --clean-duration-s 2.0 --noise-duration-s 2.0

# ---------- 2. manifests ---------------------------------------------------
log "=== STAGE 2/6: build manifests ==="
run "${PY}" scripts/prepare_data.py \
    --data-root "${DATA_ROOT}" \
    --output "${MANIFEST_DIR}" \
    --min-duration 0.5 \
    --max-duration 30.0

for f in clean noise rir; do
    path="${MANIFEST_DIR}/${f}.jsonl"
    [[ -s "${path}" ]] || die "Manifest empty after generation: ${path}"
    n=$(wc -l < "${path}" | tr -d ' ')
    log "${f}.jsonl: ${n} entries"
done

# ---------- 3. train -------------------------------------------------------
log "=== STAGE 3/6: train (1 mini-epoch) ==="
train_args=(--config "${CONFIG}")
[[ -n "${DEVICE}" ]] && train_args+=(--device "${DEVICE}")
run "${PY}" scripts/train.py "${train_args[@]}"

# Find a checkpoint we can use for eval/infer/export.
CHECKPOINT="$(ls -t "${RUN_DIR}/smoke"/*.pt 2>/dev/null | head -n1 || true)"
[[ -n "${CHECKPOINT}" ]] || die "No checkpoint produced in ${RUN_DIR}/smoke/ — training likely failed"
log "Using checkpoint: ${CHECKPOINT}"

# ---------- 4. evaluate ----------------------------------------------------
log "=== STAGE 4/6: evaluate ==="
EVAL_OUT="${RUN_DIR}/smoke_eval.json"
eval_args=(scripts/evaluate.py
    --config "${CONFIG}"
    --checkpoint "${CHECKPOINT}"
    --clean-manifest "${MANIFEST_DIR}/clean.jsonl"
    --noise-manifest "${MANIFEST_DIR}/noise.jsonl"
    --rir-manifest "${MANIFEST_DIR}/rir.jsonl"
    --num-examples "${NUM_EVAL}"
    --output "${EVAL_OUT}"
    --no-pesq --no-stoi)
[[ -n "${DEVICE}" ]] && eval_args+=(--device "${DEVICE}")
run "${PY}" "${eval_args[@]}"
log "Eval JSON -> ${EVAL_OUT}"

# ---------- 5. build a noisy test wav and infer ----------------------------
log "=== STAGE 5/6: build a noisy test wav and enhance it ==="
CLEAN_SRC="$(ls "${DATA_ROOT}/clean/synth"/*.wav | head -n1)"
NOISE_SRC="$(ls "${DATA_ROOT}/noise/synth"/*.wav | head -n1)"
NOISY_WAV="${RUN_DIR}/smoke_noisy.wav"
CLEAN_REF="${RUN_DIR}/smoke_clean_ref.wav"
OUTPUT_WAV="${RUN_DIR}/smoke_enhanced.wav"

run "${PY}" scripts/make_noisy_test.py \
    --clean "${CLEAN_SRC}" --noise "${NOISE_SRC}" --snr-db 5.0 \
    --output "${NOISY_WAV}" --clean-out "${CLEAN_REF}"

infer_args=(scripts/infer.py
    --config "${CONFIG}"
    --checkpoint "${CHECKPOINT}"
    --input "${NOISY_WAV}"
    --output "${OUTPUT_WAV}")
[[ -n "${DEVICE}" ]] && infer_args+=(--device "${DEVICE}")
run "${PY}" "${infer_args[@]}"
[[ -s "${OUTPUT_WAV}" ]] || die "Inference produced no output at ${OUTPUT_WAV}"

# Quick before/after metrics. soundfile on Windows rejects MSYS-style /d/ paths,
# so we hand it native paths via cygpath when available.
to_native() { command -v cygpath >/dev/null 2>&1 && cygpath -w "$1" || echo "$1"; }
NOISY_NAT="$(to_native "${NOISY_WAV}")"
CLEAN_NAT="$(to_native "${CLEAN_REF}")"
OUT_NAT="$(to_native "${OUTPUT_WAV}")"
SMOKE_NOISY="${NOISY_NAT}" SMOKE_CLEAN="${CLEAN_NAT}" SMOKE_OUT="${OUT_NAT}" \
"${PY}" - <<'PYEOF'
import os, numpy as np, soundfile as sf
def read(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr
def si_sdr(est, ref, eps=1e-8):
    ref = ref - ref.mean(); est = est - est.mean()
    n = min(ref.size, est.size); ref, est = ref[:n], est[:n]
    s_target = (np.dot(est, ref) / (np.dot(ref, ref) + eps)) * ref
    e_noise = est - s_target
    return 10 * np.log10((np.sum(s_target**2) + eps) / (np.sum(e_noise**2) + eps))
clean, sr = read(os.environ["SMOKE_CLEAN"])
noisy, _  = read(os.environ["SMOKE_NOISY"])
out, _    = read(os.environ["SMOKE_OUT"])
print(f"  sr              = {sr}")
print(f"  clean rms       = {np.sqrt((clean**2).mean()):.4f}")
print(f"  noisy rms       = {np.sqrt((noisy**2).mean()):.4f}")
print(f"  enhanced rms    = {np.sqrt((out**2).mean()):.4f}")
print(f"  SI-SDR noisy    = {si_sdr(noisy, clean):+.2f} dB  (input)")
print(f"  SI-SDR enhanced = {si_sdr(out,   clean):+.2f} dB  (model output)")
print(f"  delta           = {si_sdr(out, clean) - si_sdr(noisy, clean):+.2f} dB")
PYEOF
log "Noisy in : ${NOISY_WAV}"
log "Clean ref: ${CLEAN_REF}"
log "Enhanced : ${OUTPUT_WAV}"

# ---------- 6. export ONNX -------------------------------------------------
if [[ "${SKIP_EXPORT}" == "1" ]]; then
    warn "Skipping ONNX export (--skip-export)"
else
    log "=== STAGE 6/6: export ONNX ==="
    ONNX_OUT="${RUN_DIR}/smoke.onnx"
    if "${PY}" scripts/export_onnx.py \
            --config "${CONFIG}" \
            --checkpoint "${CHECKPOINT}" \
            --output "${ONNX_OUT}" \
            --sample-length-s 0.5 \
            --opset 17; then
        log "ONNX -> ${ONNX_OUT}"
    else
        warn "ONNX export failed (likely missing 'onnx' package); rerun with --skip-export to suppress"
    fi
fi

end_ts=$(date +%s)
log "Smoke pipeline complete in $((end_ts - start_ts))s"
log "Inspect:"
log "  ${EVAL_OUT}"
log "  ${OUTPUT_WAV}"
log "  ${RUN_DIR}/smoke/  (checkpoints + tensorboard logs)"
