#!/usr/bin/env bash
# Stage 2: train the enhancement model.
#
# Usage:
#   scripts/pipeline_train.sh                                # default config
#   scripts/pipeline_train.sh --config configs/training.yaml
#   scripts/pipeline_train.sh --resume                       # resume latest in run_dir
#   scripts/pipeline_train.sh --device cuda --resume

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

CONFIG="${REPO_ROOT}/configs/training.yaml"
DEVICE=""
RESUME=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --resume) RESUME=1; shift ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) die "Unknown flag: $1" ;;
    esac
done

[[ -f "${CONFIG}" ]] || die "Config not found: ${CONFIG}"
cd "${REPO_ROOT}"

brand_banner "train | config=$(basename "${CONFIG}") | device=${DEVICE:-auto} | resume=${RESUME}"

# Best-effort manifest preflight — train will fail loudly if these are missing.
for name in clean noise; do
    if [[ ! -s "manifests/${name}.jsonl" ]]; then
        warn "manifests/${name}.jsonl missing or empty — run scripts/pipeline_data.sh first"
    fi
done

cmd=("${PY}" scripts/train.py --config "${CONFIG}")
[[ -n "${DEVICE}" ]] && cmd+=(--device "${DEVICE}")
[[ "${RESUME}" == "1" ]] && cmd+=(--resume)

log "Starting training: ${cmd[*]}"
run "${cmd[@]}"
log "Training run finished. Checkpoints in ./runs/"
