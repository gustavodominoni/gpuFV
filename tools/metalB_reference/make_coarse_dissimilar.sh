#!/usr/bin/env bash
# Phase 9 test case EB_3D_coarse_dissimilar: EB_3D_coarse unchanged (mesh,
# beam, settings, its metal as metal A) except that the plate on the x > 0
# side of the beam path is metal B. The joint runs along the beam path: the
# beam travels along z at x = 0 (HS_bg 0, no oscillation), and with 45
# cells across x one column of cells is centred on x = 0, which gets
# alpha.metalB = 0.5.
#
# Metal B: the low-carbon steel of beamWeldFoam PR #4's tutorial
# EB_3D_dissimilar (its physicalProperties.metalB), or the file given.
#
#   tools/metalB_reference/make_coarse_dissimilar.sh [target] [physicalProperties.metalB]
#       (default target cases/EB_3D_coarse_dissimilar)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
src="$GPUFV_ROOT/cases/EB_3D_coarse"
out="${1:-$GPUFV_ROOT/cases/EB_3D_coarse_dissimilar}"
props="${2:-$GPUFV_ROOT/reference/beamWeldFoam-metalB-f6c23dc/tutorials/EB_3D_dissimilar/constant/physicalProperties.metalB}"

[ -e "$out" ] && { echo "make_coarse_dissimilar: $out exists (remove it first)"; exit 1; }
[ -f "$props" ] || { echo "make_coarse_dissimilar: $props not found"; exit 1; }

mkdir -p "$out"
cp -r "$src/system" "$src/initial" "$out/"
cp -r "$src/constant" "$out/"
cp "$props" "$out/constant/physicalProperties.metalB"

# alpha.metalB: alpha.phase1's boundary conditions, value 0
sed -e 's/\balpha\.phase1\b/alpha.metalB/g' "$src/initial/alpha.phase1" \
    > "$out/initial/alpha.metalB"

cat > "$out/system/setFieldsDict" <<'EOF'
/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  13
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       dictionary;
    location    "system";
    object      setFieldsDict;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

// EB_3D_coarse's plate (metal A), with the x > 0 side of the beam path made
// of metal B (gpuFV tools/metalB_reference/make_coarse_dissimilar.sh)

defaultFieldValues
(
    volScalarFieldValue alpha.phase1 0
    volScalarFieldValue alpha.metalB 0
);

regions
(
    // The plate, as in EB_3D_coarse
    boxToCell
    {
        box (-85 0.001 -1) (85 0.003 1);
        fieldValues
        (
            volScalarFieldValue alpha.phase1 1.0
        );
    }

    // Metal B for x > 0 (cell centres from x = 6.67e-5 m)
    boxToCell
    {
        box (1e-5 0.001 -1) (85 0.003 1);
        fieldValues
        (
            volScalarFieldValue alpha.metalB 1.0
        );
    }

    // The joint: the column of cells centred on x = 0, under the beam
    boxToCell
    {
        box (-1e-5 0.001 -1) (1e-5 0.003 1);
        fieldValues
        (
            volScalarFieldValue alpha.metalB 0.5
        );
    }
);


// ************************************************************************* //
EOF

(
    cd "$out"
    cp -r initial 0
    setFields > log.setFields 2>&1
    touch "$(basename "$out").foam"
)
grep -E 'boxToCell|Selected|cells' "$out/log.setFields" | head -12
echo "make_coarse_dissimilar: $out"
