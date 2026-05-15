#!/usr/bin/env bash
# Run the unit-test suite. Falls back to unittest if pytest isn't installed.
#
# Usage:
#   scripts/pipeline_test.sh                # all tests
#   scripts/pipeline_test.sh tests/test_signal.py
#   scripts/pipeline_test.sh -- -k stft     # forward extra args to pytest after --

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

cd "${REPO_ROOT}"

if "${PY}" -c "import pytest" >/dev/null 2>&1; then
    run "${PY}" -m pytest -v "$@"
else
    warn "pytest not installed, falling back to unittest discovery"
    run "${PY}" -m unittest discover -s tests -v
fi
