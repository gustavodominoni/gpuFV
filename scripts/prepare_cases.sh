#!/usr/bin/env bash
# Make working copies of the user's cases inside ~/gpuFV/cases. The
# originals are only read, never modified.
#
#   LasSim_1            the timed WSL run's inputs; mesh (75x75x240 =
#                       1.35M cells) and 0/ generated here as its Allrun does
#   LasSim_1_45x45x180  the Windows TestProject copy as-is (its polyMesh
#                       is an older 45x45x180 = 364,500-cell mesh)
#   EB_3D_coarse        from the beamWeldFoam tutorial (mesh generated here)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
cases="$GPUFV_ROOT/cases"
mkdir -p "$cases"

lassim_src="$HOME/OpenFOAM/gustavodominoni-13/simulations/LasSim_1"
if [ ! -d "$cases/LasSim_1" ]; then
    echo "Preparing LasSim_1 (1.35M cells)"
    mkdir -p "$cases/LasSim_1"
    cp -r "$lassim_src/system" "$lassim_src/constant" "$lassim_src/initial" \
        "$cases/LasSim_1/"
    rm -rf "$cases/LasSim_1/constant/polyMesh"
    (
        cd "$cases/LasSim_1"
        cp -r initial 0
        blockMesh > log.blockMesh 2>&1
        setFields > log.setFields 2>&1
        touch LasSim_1.foam
    )
fi

lassim_win="/mnt/c/Users/gustavo.dominoni/Documents/TestProject/LasSim_1"
if [ ! -d "$cases/LasSim_1_45x45x180" ]; then
    echo "Copying LasSim_1_45x45x180"
    mkdir -p "$cases/LasSim_1_45x45x180"
    cp -r "$lassim_win/0" "$lassim_win/constant" "$lassim_win/system" \
        "$cases/LasSim_1_45x45x180/"
    # decomposition data is not needed by the copy
    rm -f "$cases/LasSim_1_45x45x180/constant/polyMesh/cellProc"
    touch "$cases/LasSim_1_45x45x180/LasSim_1_45x45x180.foam"
fi

eb_src="$HOME/OpenFOAM/gustavodominoni-13/beamWeldFoam/tutorials/EB_3D_coarse"
if [ ! -d "$cases/EB_3D_coarse" ]; then
    echo "Preparing EB_3D_coarse"
    mkdir -p "$cases/EB_3D_coarse"
    cp -r "$eb_src/system" "$eb_src/constant" "$eb_src/initial" \
        "$cases/EB_3D_coarse/"
    rm -rf "$cases/EB_3D_coarse/constant/polyMesh"
    (
        cd "$cases/EB_3D_coarse"
        cp -r initial 0
        blockMesh > log.blockMesh 2>&1
        setFields > log.setFields 2>&1
        touch EB_3D_coarse.foam
    )
fi

du -sh "$cases"/*
