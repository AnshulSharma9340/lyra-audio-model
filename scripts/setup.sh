#!/usr/bin/env bash
# Installs Python dependencies and creates the on-disk layout the rest of the
# pipeline expects (data/, manifests/, runs/, cache/).
#
# Usage:
#   scripts/setup.sh                    # install into the active interpreter
#   scripts/setup.sh --venv             # create .venv first, then install
#   scripts/setup.sh --venv --force     # recreate .venv from scratch

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

USE_VENV=0
FORCE=0
for arg in "$@"; do
    case "$arg" in
        --venv)  USE_VENV=1 ;;
        --force) FORCE=1 ;;
        -h|--help)
            sed -n '2,8p' "$0"; exit 0 ;;
        *) die "Unknown flag: $arg" ;;
    esac
done

cd "${REPO_ROOT}"

if [[ "${USE_VENV}" == "1" ]]; then
    if [[ "${FORCE}" == "1" && -d ".venv" ]]; then
        log "Removing existing .venv"
        rm -rf .venv
    fi
    if [[ ! -d ".venv" ]]; then
        run "${PY}" -m venv .venv
    fi
    if   [[ -x ".venv/Scripts/python.exe" ]]; then PY="${REPO_ROOT}/.venv/Scripts/python.exe"
    elif [[ -x ".venv/bin/python"          ]]; then PY="${REPO_ROOT}/.venv/bin/python"
    else die "venv created but no python found inside .venv"
    fi
    export PY
    log "Using interpreter: ${PY}"
fi

run "${PY}" -m pip install --upgrade pip
run "${PY}" -m pip install -r requirements.txt

# Layout used by configs/base.yaml.
for d in data manifests runs cache; do
    if [[ ! -d "${d}" ]]; then
        log "Creating ${d}/"
        mkdir -p "${d}"
    fi
done

log "Setup complete. Next: scripts/pipeline_data.sh"
