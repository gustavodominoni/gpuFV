#!/usr/bin/env bash
# Record (or verify) a fingerprint of the user's existing work areas so we can
# prove gpuFV never modified them.
#
#   scripts/snapshot_untouched.sh record   # writes reference/untouched.manifest
#   scripts/snapshot_untouched.sh verify   # compares against it, exit 1 on change
#
# Source code and the beamWeldFoam library are hashed (sha256). Large
# simulation data is fingerprinted by path, size and mtime (hashing 18 GB
# every time would be too slow).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$GPUFV_ROOT/reference/untouched.manifest"
OF_USER="$HOME/OpenFOAM/gustavodominoni-13"

fingerprint()
{
    # Hash source, dictionaries and the compiled user library/binaries
    find "$OF_USER/beamWeldFoam" "$OF_USER/platforms" \
        -type f -print0 2>/dev/null \
        | sort -z \
        | xargs -0 -r sha256sum

    # Path, size and mtime for everything else (simulation data)
    find "$OF_USER" \
        -path "$OF_USER/beamWeldFoam" -prune -o \
        -path "$OF_USER/platforms" -prune -o \
        -type f -printf '%p %s %T@\n' 2>/dev/null \
        | sort

    # Shell start-up files that must stay unchanged
    for f in "$HOME/.bashrc" "$HOME/.profile"; do
        [ -f "$f" ] && sha256sum "$f"
    done
}

case "${1:-}" in
    record)
        mkdir -p "$(dirname "$MANIFEST")"
        fingerprint > "$MANIFEST"
        echo "Recorded $(wc -l < "$MANIFEST") entries in $MANIFEST"
        ;;
    verify)
        if [ ! -f "$MANIFEST" ]; then
            echo "No manifest at $MANIFEST; run '$0 record' first" >&2
            exit 2
        fi
        if diff <(fingerprint) "$MANIFEST" > /dev/null; then
            echo "OK: user work areas unchanged ($(wc -l < "$MANIFEST") entries)"
        else
            echo "CHANGED: differences against $MANIFEST:" >&2
            diff <(fingerprint) "$MANIFEST" >&2 || true
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 record|verify" >&2
        exit 2
        ;;
esac
