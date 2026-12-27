#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v python3 >/dev/null 2>&1; then
    echo 'Python 3 is required.' >&2
    exit 1
fi
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install numpy matplotlib sounddevice pillow
if [ "$(uname -s)" = Darwin ]; then
    .venv/bin/python -m pip install --only-binary=:all: 'pyobjc-core<12' 'pyobjc-framework-Cocoa<12' || echo 'Native Thai renderer unavailable; using Pillow fallback.'
fi
if [ "${1:-}" = '--headless' ]; then
    shift
    exec .venv/bin/python vbn.py "$@"
fi
exec .venv/bin/python viewer.py "$@"
