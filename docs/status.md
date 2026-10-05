# gpuFV status

Build order and acceptance gates: [plan.md](plan.md).

## Phase 0: setup, baseline, reference data

| Item | Status |
|---|---|
| Toolchain | Done, **without sudo**: micromamba + conda env in `third_party/conda` with CUDA 12.4 (matches driver 552.74) and GCC 12 with its own sysroot. This avoids the CUDA-math-header conflict with the system glibc 2.43 and leaves the system untouched. Only curated wrappers go on `PATH`; conda's `lib/` is never on `LD_LIBRARY_PATH` (libraries are found through RUNPATH) |
| AmgX | v2.5.0 built for sm_89 into `third_party/install`. Smoke test: 64^3 Poisson, PCG + aggregation AMG, residual reduced 1e6 in 28 iterations, 0.15 s (untuned) |
| Isolation | `scripts/check_isolation.sh` passes: the user work fingerprint (14,350 entries) is unchanged, and a plain shell still uses system g++ 15/OpenFOAM, with beamWeldFoam loading and running |
| Cases | `cases/LasSim_1` (1.35M cells, built from the timed WSL run's inputs like its Allrun), `cases/LasSim_1_45x45x180` (the Windows copy; its polyMesh is an older 364,500-cell mesh), `cases/EB_3D_coarse` (364,500 cells) |
| CPU baseline with logs | Done for the pre-melt window (t = 0.007 → 0.0071): base8 measured 5.59 s/step, the user's historical rate was 3.89 s/step (the reference used), base1 16.5 s/step. See [baseline.md](baseline.md) |
| Tolerance study (CPU) | Done for the pre-melt window: p_rgh 1e-8/0.01 + p_rghFinal 1e-9 + T 1e-10 gives 2.90 s/step with fields ≤1e-5 (T) relative to max. The fusion-zone question needs a window with melting (go-ahead needed) |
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

## Phase 2: operators, FvMatrix, oracle harness

Acceptance gate **met**. `tests/run_oracle.sh` (`apps/gpuFVOracle`) evaluates each operator through OpenFOAM's `fvc`/`fvm` and through the engine, in the same process and on the same fields. It compares every value: internal and boundary values for `fvc`; diag, lower, upper, source, internal/boundary coefficients and face-flux correction for `fvm`, plus the presence flags.

| Criterion | Result |
|---|---|
| Oracle build: interpolate, grad, div and laplacian assembly bitwise | Yes. **Every** operator is bitwise identical (250/250 value checks per run) on all meshes and both backends |
| Release build: remaining operators ≤ 1e-14 relative | All operators ≤ 9.8e-16 relative. Differences of larger terms (boundary coefficients, face fluxes) are measured relative to their operands; 204–228 of 250 checks are exact even in release |
| Test meshes | LasSim_1 at t = 0.007 (1.35M cells, real fields); a graded, twisted (non-orthogonal) blockMesh with `symmetryPlane` and `symmetry` patches; a snappyHexMesh polyhedral mesh around a sphere (5,962 cells); a 2-D (empty) skewed, graded mesh |
| Structured (test) backend vs unstructured ≤ 1e-12 | Bitwise identical on the three single-block meshes (graded, 2-D, LasSim_1), because the cell→face connectivity is computed arithmetically from (i, j, k) in blockMesh numbering (`core/src/mesh/CellFaces.cuh`) |

Operators covered:

- **fvc:**
  - `interpolate`: linear, upwind, linearUpwind, vanLeer; scalar and vector;
  - `flux`;
  - `snGrad`: corrected and uncorrected;
  - Gauss `grad` of scalar and vector fields;
  - `div`: of a surface field, of a vector or tensor field, and `div(phi, vf)` with each scheme;
  - `surfaceIntegrate`, `surfaceSum`, `reconstruct`, `average`;
  - Euler `ddt`, including `ddt(rho, vf)`, and `ddtCorr`.
- **fvm:**
  - Euler `ddt`: plain, with a field density and with a uniform density;
  - `laplacian`: uniform, vol and surface coefficients; corrected and uncorrected; scalar and vector;
  - `div`: linear, upwind, linearUpwind, vanLeer;
  - `Sp`, `Su`, `SuSp`.
- **FvMatrix:**
  - `+=`, `-=` across symmetric, asymmetric and diagonal combinations, negation, sources;
  - `relax`, `setReference`, `A`, `H` (scalar and vector), `H1`, `flux`.

Run it with `tests/run_oracle.sh` (included in `tests/run_all.sh`).

### Findings that shaped the implementation

- **OpenFOAM 13 here is compiled with FMA contraction** (openfoam.org package, x86-64-v3).
  - Bitwise reproduction therefore means evaluating the exact fused multiply-add forms GCC produced in each OpenFOAM loop.
  - Which form applies depends on the expression, on vectorization, and on the scalar epilogue of per-patch loops.
  - All forms were identified with probes (`tools/fmaprobe/`) and `gpuFVOracle -diagnose`, and are documented in [fma-contraction.md](fma-contraction.md). New kernels must follow it.
- **Constraint patches** (`symmetry`, `symmetryPlane`).
  - OpenFOAM imposes the constraint condition on every field. So an operator result's `correctBoundaryConditions()` evaluates the symmetry condition there, not the extrapolation. This applies to scalar, vector and tensor values.
  - `symmetryPlane` uses the polyPatch's plane normal, which the session passes in through the mesh view.
- **fvSchemes lookup** follows `fvSchemes::lookupScheme`: exact key, then regular-expression keys (most recently defined first), then the name with group suffixes removed (`div(phi,alpha.phase1)` → `div(phi,alpha)`), then the category default.

### Deviations from the plan text

- The oracle build is not "no FMA"; it is "OpenFOAM's FMA forms explicitly, nothing else fused".
- The structured backend is test-only and switched at run time (`EngineOptions::meshBackend`), not a compile-time policy yet. Its internal-face addressing is arithmetic; boundary faces come from a per-cell table. The compile-time policy and the full structured fast path remain Phase 8.
- Tensor fields on symmetry patches keep their values; evaluating those conditions for tensor fields is refused with a clear error. Operators that produce tensors evaluate them as OpenFOAM does.

## Phase 3: linear solvers (in progress)

Done so far:
- `core/src/linsolve/LduOps`: the system a segregated solve works on (`fvMatrix::solveSegregated`: diag + internalCoeffs, source + boundaryCoeffs), `lduMatrix::Amul` (fused per face, as OpenFOAM's compiled code), `sumA`, and the normalised initial residual (`lduMatrix::solver::normFactor`, `gSumMag(b - A psi)/normFactor`).
- Sums are sequential in index order in the oracle core (OpenFOAM's serial `gSum`) and CUB tree reductions in the release core.
- Engine API: `Engine::matrixResidual(id, cmpt)`.
- `gpuFVOracle` checks residual and normFactor for every non-diagonal matrix it builds (21 per run; OpenFOAM's `diagonalSolver` computes no residual). Result: bitwise identical with the oracle core on all 4 meshes and both backends. With the release core, the largest difference is 6.9e-12 relative (LasSim_1 UEqn residual, 1.35M terms), within the reordered-sum bound these checks use (2·n·eps for normFactor, twice that for the residual; 6e-10 and 1.2e-9 on LasSim_1). The per-cell terms are the same in both cores, so the difference comes only from the summation order.

Next: Krylov solvers (PCG, PBiCGStab), preconditioners (DIC/DILU, symGS), the AmgX wrapper, solver performance events and OpenFOAM-format log lines.

### Reference case (decision 2026-10-05)

From Phase 3 on, the primary comparison case is the beamWeldFoam tutorial EB_3D_coarse (364,500 cells, same solver settings as LasSim_1), not LasSim_1, whose setup is not a trustworthy reference. This applies to:
- the solver acceptance systems (dumped `p_rgh` and Temperature matrices);
- the CPU speed baseline;
- the Phase 6 validation.

LasSim_1 stays in the operator oracle only as a large-mesh test. No EB_3D_coarse reference run exists yet (only its initial fields); one needs the user's go-ahead.
