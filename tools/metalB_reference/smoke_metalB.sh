#!/usr/bin/env bash
# Phase 9: smoke test of the metal-B CPU reference on its own tutorial
# (EB_3D_dissimilar, 30x30x120): blockMesh, setFields, then [steps] steps
# (default 5) of foamRun -solver beamWeldFoamMetalB from t = 0, serial,
# nice -n 19. The case's writeObjects function object writes the
# intermediate metal-B fields gpuFV's stage checks compare against
# (metalBSurfaceFraction, gradMetalBSurfaceFraction, metalBMoleFraction,
# alphaPhi.metalB) and the mixture's nu; the solver code is unchanged.
#
#   tools/metalB_reference/smoke_metalB.sh [steps]
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export LD_LIBRARY_PATH="$GPUFV_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f "$GPUFV_LIBBIN/libbeamWeldFoamMetalB.so" ] || { echo "run build.sh first"; exit 1; }

steps="${1:-5}"
tut="$GPUFV_ROOT/reference/beamWeldFoam-metalB-f6c23dc/tutorials/EB_3D_dissimilar"
w="$GPUFV_ROOT/build/metalB_smoke"
rm -rf "$w"
cp -r "$tut" "$w"
cd "$w"
cp -r initial 0
blockMesh > log.blockMesh 2>&1 || { tail -20 log.blockMesh; exit 1; }
setFields > log.setFields 2>&1 || { tail -20 log.setFields; exit 1; }

foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
cat >> system/controlDict <<'EOF'

functions
{
    metalBFields
    {
        type            writeObjects;
        libs            ("libutilityFunctionObjects.so");
        objects         (metalBSurfaceFraction gradMetalBSurfaceFraction
                         metalBMoleFraction alphaPhi.metalB nu);
        writeOption     anyWrite;
        writeControl    writeTime;
    }
}
EOF

t1=$(date +%s)
nice -n 19 foamRun -solver beamWeldFoamMetalB > log.foamRun 2>&1 \
    || { echo "foamRun failed:"; tail -40 log.foamRun; exit 1; }
echo "smoke_metalB: $(grep -c '^Time = ' log.foamRun) steps in $(( $(date +%s) - t1 )) s"
grep -E 'Selecting solver|second metal|Metal B ' log.foamRun
grep -iE 'warning|writeObjects' log.foamRun | sort | uniq -c | head -10 || true
t=$(ls -d [0-9]* | sort -g | tail -1)
echo "written t = $t:"
ls "$t"
for f in alpha.metalB metalBFraction metalBSurfaceFraction metalBMoleFraction alphaPhi.metalB nu; do
    [ -f "$t/$f" ] && echo "  have $f" || echo "  MISSING $f"
done
