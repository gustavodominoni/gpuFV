#!/usr/bin/env bash
# Prove gpuFV did not change the user's OpenFOAM work or environment:
#   1. the user work areas match the recorded fingerprint
#   2. a plain login shell (without etc/env.sh) still has the system
#      OpenFOAM setup and the beamWeldFoam solver module loads, run on a
#      throw-away copy of the EB_3D_coarse tutorial for one time step
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

"$GPUFV_ROOT/scripts/snapshot_untouched.sh" verify

work="$(mktemp -d "$GPUFV_ROOT/build/isolation.XXXXXX")"
trap 'rm -rf "$work"' EXIT

src="$HOME/OpenFOAM/gustavodominoni-13/beamWeldFoam/tutorials/EB_3D_coarse"
mkdir -p "$work/case"
cp -r "$src/system" "$src/constant" "$src/initial" "$work/case/"
rm -rf "$work/case/constant/polyMesh"

# Fresh login shell: only the user's normal ~/.bashrc environment
env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin bash -lic '
    set -e
    cd "'"$work"'/case"
    echo "which foamRun: $(which foamRun)"
    echo "g++: $(g++ -dumpfullversion)"
    echo "FOAM_USER_LIBBIN: $FOAM_USER_LIBBIN"
    case ":$PATH:" in *gpuFV*) echo "ERROR: gpuFV on PATH"; exit 1;; esac
    case ":${LD_LIBRARY_PATH:-}:" in *gpuFV*) echo "ERROR: gpuFV on LD_LIBRARY_PATH"; exit 1;; esac
    rm -rf 0 && cp -r initial 0 2>/dev/null || true
    blockMesh > log.blockMesh 2>&1
    [ -f system/setFieldsDict ] && setFields > log.setFields 2>&1
    foamDictionary -entry endTime -set "$(foamDictionary -entry startTime -value system/controlDict)" system/controlDict > /dev/null
    foamDictionary -entry writeInterval -set 1 system/controlDict > /dev/null
    foamRun -solver beamWeldFoam > log.foamRun 2>&1 || { tail -20 log.foamRun; exit 1; }
    grep -q "Selecting solver beamWeldFoam" log.foamRun
    echo "beamWeldFoam loads and runs: OK"
' 2>&1 | grep -v -E 'bash: (cannot set terminal|no job control)'
