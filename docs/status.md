# gpuFV status

Build order and acceptance gates: [plan.md](plan.md).

## Phase 0: setup, baseline, reference data

| Item | Status |
|---|---|
| Toolchain | Done, **without sudo**: micromamba + conda env in `third_party/conda` with CUDA 12.4 (matches driver 552.74) and GCC 12 with its own sysroot. This avoids the CUDA-math-header conflict with the system glibc 2.43 and leaves the system untouched. Only curated wrappers go on `PATH`; conda's `lib/` is never on `LD_LIBRARY_PATH` (libraries are found through RUNPATH) |
| AmgX | v2.5.0 built for sm_89 into `third_party/install`. Smoke test: 64^3 Poisson, PCG + aggregation AMG, residual reduced 1e6 in 28 iterations, 0.15 s (untuned) |
| Isolation | `scripts/check_isolation.sh` passes: the user work fingerprint (14,350 entries) is unchanged, and a plain shell still uses system g++ 15/OpenFOAM, with beamWeldFoam loading and running |
| Cases | `cases/LasSim_1` (1.35M cells, built from the timed WSL run's inputs like its Allrun), `cases/LasSim_1_45x45x180` (the Windows copy; its polyMesh is an older 364,500-cell mesh), `cases/EB_3D_coarse` (364,500 cells) |
| CPU baseline with logs | **Pending your go-ahead** (it uses CPU cores for hours; it will run niced in `reference/`) |
| Tolerance study (CPU) | Pending, same as above |
| Reference dumps (`beamWeldFoamDump`) | Planned with Phase 2/6 |

## Phase 1: core skeleton, session layer, C API

Acceptance gate **met**:

| Criterion | Result |
|---|---|
| Upload/download round trip bitwise identical | Yes, on all fields of LasSim_1 (1.35M), EB_3D_coarse and LasSim_1_45x45x180, including the exact write path |
| Written files equal OpenFOAM's own write | Yes: internalField and every patch value at full precision, compared with an OpenFOAM-only reader/writer (`tests/writeReference`) |
| Column CSR equals beamWeldFoam's `cellColumns_` | Yes: 18,000 columns (LasSim_1) and 8,100 (EB_3D_coarse), compared with a verbatim port of heatSource.C |
| Sum of Sf per cell ~ 0 | Max relative closure 1.9e-16 on the device (cell->face gather) |
| Boundary conditions | All 9 LasSim BC types plus mixed/noSlip/symmetry evaluated on the GPU, **bitwise identical to OpenFOAM's** `correctBoundaryConditions()` on the real meshes, with perturbed inputs (mixed-sign fluxes, non-zero velocity) to exercise every branch |
| API tests | 71 checks: lifecycle, queries, sync/async runs, pause/resume through the API and the command file, field access while paused, stop with write, error codes, event stream consistency, manifest, and no device allocations in the time loop |
| Unit tests | 1,410 assertions, release and bitwise-oracle builds |

Run the whole suite with `tests/run_all.sh`.

### Deviations from the plan text

- Toolchain: project-local conda CUDA 12.4 + GCC 12 instead of an apt install (no sudo, nothing outside `~/gpuFV`).
- Command file: `<case>/gpuFV/commands.jsonl` (JSON lines, append-only) instead of `system/gpuFVControl`. This keeps all gpuFV files out of the case's OpenFOAM directories.
- `foamRun` is not used: the session owns a port of foamRun's time loop, so any frontend (CLI now, UI later) drives the same loop through the C API.
