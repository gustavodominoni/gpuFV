# gpuFV

A GPU (CUDA C++) finite-volume solver built on OpenFOAM's logic. The first
target is a GPU port of `beamWeldFoam`, the OpenFOAM-13 laser/electron-beam
melting solver. The design and build order are in [docs/plan.md](docs/plan.md);
progress is in [docs/status.md](docs/status.md).

## Layout

| Path | Contents |
|---|---|
| `core/` | `libgpuFVcore`: CUDA numerics, no OpenFOAM or UI code |
| `session/` | `libgpuFVSession`: OpenFOAM I/O, time loop, events, commands, run manifests, C API |
| `api/gpufv.h` | the stable C API; the only interface frontends use |
| `apps/gpuFVRun/` | command-line frontend |
| `schemas/` | JSON Schemas of events, commands and run manifests |
| `tests/` | unit tests, session self-checks, API contract test, full suite |
| `scripts/` | toolchain setup, builds, case preparation, isolation checks |

## Isolation

Everything gpuFV uses lives inside this folder:

| Path | Contents |
|---|---|
| `etc/env.sh` | project-only environment (`source ~/gpuFV/etc/env.sh`) |
| `third_party/` | toolchain (conda: CUDA 12.4, GCC 12), AmgX, JSON header |
| `platforms/<arch>[-oracle]/{lib,bin}` | all build outputs (never `$FOAM_USER_LIBBIN/APPBIN`) |
| `cases/` | working copies of cases |
| `reference/` | reference/baseline data and the untouched-snapshot manifest |

`scripts/check_isolation.sh` verifies that `~/OpenFOAM/gustavodominoni-13`
and the shell start-up files are unchanged and that OpenFOAM still runs
beamWeldFoam normally. To remove gpuFV completely, delete this folder.

## Setup and build

Step-by-step installation on a new machine (WSL, OpenFOAM 13, GPU architecture,
UI, troubleshooting): [INSTALL.md](INSTALL.md). Short version:

```bash
scripts/setup_toolchain.sh   # once: project-local CUDA toolchain (no sudo)
scripts/build_amgx.sh        # once: AmgX into third_party/install
scripts/build_all.sh         # core (release + oracle), session, apps
scripts/prepare_cases.sh     # copies of LasSim_1 / EB_3D_coarse into cases/
tests/run_all.sh             # full regression suite
```

The GPU architecture defaults to 89 (Ada). For another GPU, export `GPUFV_CUDA_ARCHS` (e.g. `75` for
Turing/RTX 20xx, `86` for Ampere/RTX 30xx) before `build_amgx.sh` and `build_all.sh`; both scripts read it.
The NVIDIA driver should support CUDA 12.4 (Windows driver 551.61 or newer); an older driver cannot translate
PTX, so it only works when the build has native code for its GPU.

## Running

```bash
source ~/gpuFV/etc/env.sh
gpuFVRun -case cases/LasSim_1 -solver none -steps 100     # pass-through solver
gpuFVRun -case cases/LasSim_1 -check roundtrip,boundaries,columns
```

While a run is going, append commands to `<case>/gpuFV/commands.jsonl`,
e.g. `{"id":"1","command":"pause"}` (see `schemas/commands.json`). Each run
writes `<case>/gpuFV/runs/<id>/run.json` and `events.jsonl`.

Set `GPUFV_ORACLE=1` before sourcing `etc/env.sh` to use the bitwise-oracle
core (no FMA contraction), which reproduces OpenFOAM's arithmetic exactly.

A beamWeldFoam case with a second metal (`constant/physicalProperties.metalB`
and `alpha.metalB`, beamWeldFoam PR #4) runs with the same `-solver
beamWeldFoam`; see Phase 9 in [docs/status.md](docs/status.md).
