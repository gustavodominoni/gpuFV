#!/bin/bash
# Developer check: byte-compile, import every module, run the tests.
# CPU only, no GPU, no writes outside ui/ (tests use pytest's tmp dirs).
set -u
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$UI" || exit 1
PY=.venv/bin/python
$PY -m compileall -q gpufv_ui tests || exit 1
$PY - <<'EOF'
import importlib, pkgutil, gpufv_ui
for m in pkgutil.walk_packages(gpufv_ui.__path__, "gpufv_ui."):
    if m.name.endswith("__main__"):
        continue
    importlib.import_module(m.name)
from gpufv_ui.web.shell import VIEWS
print("imports ok;", len(VIEWS), "views:", " ".join(VIEWS))
EOF
mkdir -p "$UI/.runtime"      # a fresh tree has no .runtime: pytest's --basetemp needs its parent
$PY -m pytest -q -p no:cacheprovider --basetemp="$UI/.runtime/pytest" tests "$@"
