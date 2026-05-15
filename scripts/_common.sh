#!/usr/bin/env bash
# Shared helpers sourced by the other pipeline scripts.
# Resolves the repo root, picks a python interpreter, and provides log/run helpers.

set -euo pipefail

# Resolve repo root as the parent of the directory containing this file.
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_COMMON_DIR}/.." && pwd)"
export REPO_ROOT
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Pick a python interpreter: prefer $PYTHON, then the project venv, then python3, then python.
if [[ -n "${PYTHON:-}" ]]; then
    PY="${PYTHON}"
elif [[ -x "${REPO_ROOT}/.venv/Scripts/python.exe" ]]; then
    PY="${REPO_ROOT}/.venv/Scripts/python.exe"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PY="${REPO_ROOT}/.venv/bin/python"
else
    # Try a few candidates and accept the first one that actually runs.
    # On Windows, `python3` is often a Microsoft Store stub that prints a
    # message and exits non-zero — so we test --version, not just `command -v`.
    PY=""
    for cand in python python3 py; do
        if command -v "${cand}" >/dev/null 2>&1 && "${cand}" --version >/dev/null 2>&1; then
            PY="$(command -v "${cand}")"
            break
        fi
    done
    if [[ -z "${PY}" ]]; then
        echo "ERROR: no working python interpreter found (set \$PYTHON to override)" >&2
        exit 1
    fi
fi
export PY

log()  { printf '\033[1;36m[%s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '\033[1;33m[%s] WARN:\033[0m %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '\033[1;31m[%s] ERROR:\033[0m %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

# Print the brand banner — silent if the python module isn't importable yet.
brand_banner() {
    PYTHONIOENCODING=utf-8 "${PY}" -c "from src.branding import print_banner; print_banner('${1:-}')" 2>/dev/null || true
}

# Echo + run a command, failing fast.
run() {
    log "$*"
    "$@"
}
