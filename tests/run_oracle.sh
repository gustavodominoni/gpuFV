#!/usr/bin/env bash
# Operator oracle: OpenFOAM's fvc/fvm against the GPU engine on the test
# meshes, with the release core (tolerance) and the bitwise-oracle core.
#
#   tests/run_oracle.sh [case ...]
#       (default: graded twoD snappy EB_3D_coarse; LasSim_1 by name only)
#
# Cases are built in build/oracle/<case> from tests/oracle/<case> (meshes
# made with blockMesh/snappyHexMesh, synthetic fields). EB_3D_coarse uses
# the tutorial's mesh and boundary conditions (cases/EB_3D_coarse, linked
# read-only) with synthetic internal values. LasSim_1 uses the
# reconstructed t = 0.007 state of reference/baseline/master (read-only,
# linked) with its real fields.
set -uo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
src="$GPUFV_ROOT/tests/oracle"
work="$GPUFV_ROOT/build/oracle"
cases=("$@")
[ ${#cases[@]} -eq 0 ] && cases=(graded twoD snappy EB_3D_coarse)

mkdir -p "$work"
status=0

prepare()
{
    local c=$1 d="$work/$1"

    if [ "$c" = LasSim_1 ]; then
        local master="$GPUFV_ROOT/reference/baseline/master"
        if [ ! -d "$master/0.007" ]; then
            echo "LasSim_1: $master/0.007 not found (run scripts/baseline/run_baseline.sh)"
            return 1
        fi
        mkdir -p "$d/system"
        sed -e 's/^startFrom .*/startFrom latestTime;/' \
            -e 's/^deltaT .*/deltaT 4e-07;/' \
            "$src/common/controlDict" > "$d/system/controlDict"
        cp "$master/system/fvSolution" "$d/system/"
        cp "$src/common/fvSchemes" "$d/system/"
        ln -sfn "$master/constant" "$d/constant"
        ln -sfn "$master/0.007" "$d/0.007"
        args=(-time 0.007 -T Temperature -U U -p p_rgh -phi phi -rho rho)
        return 0
    fi

    if [ "$c" = EB_3D_coarse ]; then
        local case="$GPUFV_ROOT/cases/EB_3D_coarse"
        if [ ! -d "$case/constant/polyMesh" ]; then
            echo "EB_3D_coarse: $case has no mesh"
            return 1
        fi
        mkdir -p "$d/system"
        cp "$src/common/controlDict" "$src/common/fvSchemes" "$d/system/"
        cp "$case/system/fvSolution" "$d/system/"
        ln -sfn "$case/constant" "$d/constant"
        ln -sfn "$case/0" "$d/0"
        args=(-synthetic -T Temperature -U U -p p_rgh -phi phi -rho rho)
        return 0
    fi

    if [ ! -f "$d/.meshed" ]; then
        rm -rf "$d"
        mkdir -p "$d"
        cp -r "$src/$c/." "$d/"
        cp "$src/common/controlDict" "$src/common/fvSolution" \
            "$src/common/fvSchemes" "$d/system/"
        (
            source "$GPUFV_ROOT/etc/env.sh"
            cd "$d"
            blockMesh > log.blockMesh 2>&1 || exit 1
            if [ -f system/snappyHexMeshDict ]; then
                snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 || exit 1
            fi
            checkMesh > log.checkMesh 2>&1 || exit 1
        ) || { echo "$c: meshing failed, see $d/log.*"; return 1; }
        touch "$d/.meshed"
    fi
    args=(-synthetic)
}

# Single-block blockMesh cases also run with the structured (test) backend
structuredCases=" graded twoD EB_3D_coarse LasSim_1 "

for c in "${cases[@]}"; do
    prepare "$c" || { status=1; continue; }
    backends=(unstructured)
    case "$structuredCases" in *" $c "*) backends+=(structured) ;; esac
    for backend in "${backends[@]}"; do
        for oracle in 0 1; do
            log="$work/$c/log.oracle.$backend.$oracle"
            (
                export GPUFV_ORACLE=$oracle
                source "$GPUFV_ROOT/etc/env.sh"
                gpuFVOracle -case "$work/$c" "${args[@]}" \
                    -meshBackend "$backend" \
                    -report "$work/$c/report.$backend.oracle$oracle.json"
            ) > "$log" 2>&1
            rc=$?
            cells=$(grep -oE 'mesh [0-9]+ cells' "$log" | head -1)
            summary=$(grep -E '^Oracle:' "$log" | head -1)
            [ -z "$summary" ] && summary="no summary (see $log)"
            printf '%-10s %-12s oracle=%d exit=%d  %-18s %s\n' \
                "$c" "$backend" "$oracle" "$rc" "$cells" "$summary"
            grep -E 'FAIL|error during setup' "$log" | head -20 | sed 's/^/        /'
            [ $rc -ne 0 ] && status=1
        done
    done
done

exit $status
