#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWIFT_DIR="${SWIFT_DIR:-$SCRIPT_DIR/ms-swift}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

cd "$SWIFT_DIR"
"$PYTHON_BIN" -m pip install -e . --no-build-isolation --no-deps
"$PYTHON_BIN" -c 'import swift; print("Installed swift from:", swift.__file__)'
