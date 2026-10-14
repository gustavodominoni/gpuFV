#!/bin/bash
# Creates ui/.venv (the GUI's own Python environment) and installs the pinned
# requirements into it. Touches nothing outside ui/: no sudo, no apt, no
# global pip, no shell startup files.
#
#   bash ~/gpuFV/ui/scripts/setup_venv.sh            # runtime + test deps
#   UNPINNED=1 bash ~/gpuFV/ui/scripts/setup_venv.sh # latest versions (to re-pin)
set -euo pipefail
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
VENV="$UI/.venv"

if [ ! -x "$VENV/bin/python" ]; then
    echo "creating $VENV with $($PY --version)"
    # --without-pip: Ubuntu's python3 may lack ensurepip (python3-venv not
    # installed); pip is bootstrapped below, inside the venv only
    "$PY" -m venv --without-pip "$VENV"
fi

if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    if ! "$VENV/bin/python" -m ensurepip --upgrade >/dev/null 2>&1; then
        echo "bootstrapping pip into the venv with get-pip.py"
        d="$UI/.cache/get-pip"
        mkdir -p "$d"
        curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$d/get-pip.py"
        # -I: isolated mode (the downloaded script does not see the cwd)
        (cd "$UI" && "$VENV/bin/python" -I "$d/get-pip.py" --no-warn-script-location -q)
    fi
fi

if [ "${UNPINNED:-0}" = 1 ]; then
    "$VENV/bin/python" -m pip install -q nicegui numpy pytest
else
    "$VENV/bin/python" -m pip install -q -r "$UI/requirements.txt"
fi
"$VENV/bin/python" -m pip freeze | grep -iE '^(nicegui|numpy|pytest|fastapi|uvicorn)=' || true
echo "venv ready: $VENV"
