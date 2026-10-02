# gpuFV

A GPU (CUDA C++) finite-volume solver built on OpenFOAM's logic. The first
target is a GPU port of `beamWeldFoam`, the OpenFOAM-13 laser/electron-beam
melting solver.

## Isolation

Everything gpuFV uses lives inside this folder:

| Path | Contents |
|---|---|
| `etc/env.sh` | project-only environment (`source ~/gpuFV/etc/env.sh`) |
| `platforms/<arch>/{lib,bin}` | all build outputs (never `$FOAM_USER_LIBBIN/APPBIN`) |
| `third_party/install` | locally built dependencies (AmgX, Catch2, ...) |
| `cases/` | working copies of cases |
| `reference/` | CPU reference/baseline runs |

`scripts/snapshot_untouched.sh verify` checks that `~/OpenFOAM/gustavodominoni-13`
and the shell start-up files are unchanged since the recorded snapshot.

To remove gpuFV completely, delete this folder.
