#!/usr/bin/env bash
# Phase 9: the CPU reference for beamWeldFoam's second metal (metal B).
#
# Exports beamWeldFoam PR #4 (gustavodominoni/beamWeldFoam, commit f6c23dc)
# into reference/beamWeldFoam-metalB-f6c23dc/ (git-ignored) as a renamed
# solver, beamWeldFoamMetalB: type name and library beamWeldFoamMetalB,
# libbeamWeldFoamMetalB.so in gpuFV's own platforms/lib, run as
# `foamRun -solver beamWeldFoamMetalB` (foamRun loads lib<solver>.so). The
# installed beamWeldFoam is never replaced. The rename is the only change:
# the intermediate metal-B fields are written by the case's writeObjects
# function object (check scripts), not by solver code.
#
#   tools/metalB_reference/make_source.sh <clone of gustavodominoni/beamWeldFoam>
#
# Then build with tools/metalB_reference/build.sh, which first checks the
# sources against SOURCE.md5 written here.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
clone="${1:?usage: make_source.sh <beamWeldFoam clone with commit f6c23dc>}"
commit=f6c23dc
out="$GPUFV_ROOT/reference/beamWeldFoam-metalB-$commit"

git -C "$clone" cat-file -e "$commit^{commit}" \
    || { echo "make_source: $clone has no commit $commit"; exit 1; }
[ -e "$out" ] && { echo "make_source: $out exists (remove it first)"; exit 1; }

mkdir -p "$out"
git -C "$clone" archive "$commit" applications/solvers/beamWeldFoam tutorials/EB_3D_dissimilar \
    | tar -x -C "$out"
src="$out/applications/solvers/beamWeldFoam"

# Rename the solver: files, class and type name, library
mv "$src/beamWeldFoam.C" "$src/beamWeldFoamMetalB.C"
mv "$src/beamWeldFoam.H" "$src/beamWeldFoamMetalB.H"
sed -i -E 's/\bbeamWeldFoam\b/beamWeldFoamMetalB/g' "$src"/*.C "$src"/*.H
sed -i -E 's/^beamWeldFoam\.C$/beamWeldFoamMetalB.C/;
           s#^LIB = .*#LIB = $(GPUFV_LIBBIN)/libbeamWeldFoamMetalB#' "$src/Make/files"

echo "$commit" > "$out/COMMIT"
(cd "$src" && md5sum *.C *.H Make/files Make/options) > "$out/SOURCE.md5"
echo "make_source: $out"
cat "$src/Make/files"
