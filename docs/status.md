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

## Phase 3: linear solvers

Acceptance gate **met on the reference case** (2026-10-06):
- Every dumped EB_3D_coarse system (early steps and the melting regime from the user's run) converges on the GPU, with a true residual at OpenFOAM's level and solutions within tolerance-consistent bounds.
- p_rgh per time step in the melting regime: about 71 ms with the structured geometric multigrid, against 385–427 ms on the user's 6 CPU ranks (5.4–6.0×).

Not measured: LasSim_1-size systems (LasSim_1 is no longer the reference, see the end of this section). Temperature, which the gate does not cover, is about 2× the 6-rank CPU.

### Done

**lduMatrix operations** (`core/src/linsolve/LduOps`):
- The system a segregated solve works on (`fvMatrix::solveSegregated`: diag + internalCoeffs, source + boundaryCoeffs).
- `lduMatrix::Amul`, `residual` and `sumA`, fused per face as in OpenFOAM's compiled code.
- The normalised residual (`lduMatrix::solver::normFactor`, `gSumMag(b - A psi)/normFactor`).
- Reductions (`gSum`, `gSumMag`, `gSumProd`, `gSumSqr`) leave their result in device memory. The oracle core sums sequentially with the package's rounding (see [fma-contraction.md](fma-contraction.md)):
  - `sumProd<scalar>`: products rounded, except that the last product of an odd count is fused;
  - `sumSqr`: products rounded in the 4-wide body, the remaining up to 3 fused.

  The release core uses CUB tree reductions.

**Solver controls in the core.**
- `control/Dictionary` parses the subset of OpenFOAM's dictionary syntax that the controls use. Keys can be regular expressions, looked up exact name first, then patterns, most recent first.
- `linsolve/SolverControls` follows `solution::solverDict` and `lduMatrix::solver::readControls`:
  - defaults: tolerance 1e-6, relTol 0, maxIter 1000, minIter 0;
  - `maxIter 0` solves nothing;
  - only `type segregated`.
- The session passes `mesh.solution().solversDict()` as OpenFOAM read it, with 17-digit numbers (`gpuFV::uploadSolvers`).

**Engine API.**
- `Engine::solve(matrix, name)` gives `fvMatrix::solve(solverDict(name))` semantics:
  - the valid components only (2-D skips the empty direction);
  - component field names (`Ux`, ...);
  - the diagonal solver for diagonal matrices;
  - `correctBoundaryConditions()` afterwards.
- It returns OpenFOAM's solverPerformance per component.
- Also new: `Engine::setSolvers` and `Engine::assignField`.

**Solvers** (`linsolve/Solvers`):

| fvSolution | GPU |
|---|---|
| PCG, PBiCGStab | OpenFOAM's algorithms, iteration logic, convergence, minIter/maxIter and singularity tests |
| preconditioner `none`, `diagonal` | OpenFOAM's |
| `DIC`, `FDIC`, `DILU` | Multicolour incomplete factorisation: OpenFOAM's DIC/DILU applied in colour order |
| smoothSolver `GaussSeidel`, `symGaussSeidel`, `nonBlockingGaussSeidel` | Multicolour Gauss-Seidel |
| `GAMG` | Flexible CG (gpuFV's loop, OpenFOAM's convergence rules) preconditioned by one multigrid V-cycle. On a single structured block with a symmetric matrix: gpuFV's geometric multigrid, logged as `GMG` (see "Structured geometric multigrid" below). Otherwise one AmgX V-cycle (classical AMG, Jacobi smoothing), logged as `AmgX`. The GPU-only control `gpuMultigrid auto \| structured \| AmgX` (default `auto`) chooses |

- The scalars of the iteration stay on the device. The host synchronises only where OpenFOAM tests convergence: twice per PBiCGStab iteration, once per PCG/FCG iteration, once per smoothSolver iteration.
- Solvers and preconditioners that OpenFOAM does not accept for the matrix type raise OpenFOAM's errors, e.g. DILU on a symmetric matrix.

**Mesh additions.**
- Greedy cell colouring, built at `setMesh`. It gives the 2-colour checkerboard on hex blocks.
- A CSR sparsity for AmgX, built on first use.

**AmgX wrapper** (`linsolve/Amgx`):
- One hierarchy per field. Each solve compares the coefficients with the previous solve's:
  - unchanged coefficients (the PISO correctors of a time step) reuse the hierarchy;
  - changed coefficients trigger AmgX's resetup.
- AmgX receives the matrix scaled by sign/mean|diag|, with the residual scaled to match, so its coefficients are O(1) with a positive diagonal. Without the scaling, AmgX failed on real pressure systems. Their coefficients scale with the time step (about 1e-20 at small steps), and AmgX's absolute thresholds broke the cycle.
- All hierarchies share one AmgX resources object, because AmgX's device memory pool is global. With separate resources, the process aborted at exit.
- The configuration can be replaced for tuning with `GPUFV_AMGX_CONFIG=<json file>`.

**OpenFOAM-format solver log lines** (`session/solverLog`). These are what foamLog reads.

### Verification

**Oracle.** `gpuFVOracle` has a new "fvMatrix::solve" section with 17 solves per run. Each solves the same system from the same values with OpenFOAM and the engine.
- **New fifth mesh: EB_3D_coarse.** The tutorial's mesh (364,500 cells, single block) and boundary conditions, with synthetic internal values. The density that `totalPressure` needs is generated, since the tutorial's `0/` has none. It runs with both backends and both cores, so all operators are now also checked on the primary reference case.
- **OpenFOAM's algorithms:**
  - PCG and PBiCGStab with `none`/`diagonal`, capped (tolerance 0) and converged;
  - relTol + minIter;
  - a 3-component vector solve;
  - the diagonal solver;
  - a pressure-like PCG with setReference;
  - `maxIter 0`.

  Result:
  - oracle core: iterations, initial and final residuals, and the solution are **bitwise identical**;
  - release core: same iterations, solution within 4e-15 relative.
- **Multicolour methods and AmgX.** Wherever OpenFOAM converges:
  - the GPU converges too;
  - the true residual of the GPU solution meets the acceptance bound.
    - The true residual is `sumMag(b - A psi)` as OpenFOAM computes it, normalised by the normFactor at the start of the solve, which is what the solvers' test uses.
    - The bound is 10× the larger of the target and the true residual of OpenFOAM's own solution.
    - The normFactor at the converged solution is useless as a yardstick: on nearly source-free pressure systems it shrinks with the residual, so any converged solution scores about 1.
  - Solutions agree within 1e-6 relative; measured ≤ 5e-10.

  Where OpenFOAM does not converge either, the difference is only reported.

Iterations GPU/OpenFOAM at tolerance 1e-10 (symGS capped at 1000 sweeps):

| System | graded | twoD | snappy | EB_3D_coarse | LasSim_1 |
|---|---|---|---|---|---|
| ddt − laplacian, DIC-PCG | 8/6 | 7/5 | 17/13 | 495/291 | 260/149 |
| ddt − laplacian, symGS | 13/9 | 11/8 | 51/35 | not converged on either side | not converged on either side |
| ddt − laplacian, GAMG (AmgX) | 5/2 | 5/2 | 8/4 | 164/146 | 42/23 |
| transport, DILU-PBiCGStab | 4/3 | 4/3 | 11/8 | 351/184 | 179/91 |
| laplacian + reference, DIC-PCG | 61/40 | 62/37 | 99/73 | 508/293 | 810/471 |
| laplacian + reference, GAMG (AmgX) | 34/16 | 49/19 | 53/23 | 322/52 | 216/66 |

The synthetic coefficients (diffusivity ~1 m²/s) make these systems laplacian-dominated. They are harder than beamWeldFoam's ddt-dominated Temperature equation.

**Unit tests** (2409 assertions, both builds) cover:
- dictionary parsing and lookup;
- the solver-controls rules;
- the colouring;
- end-to-end solves of a Dirichlet-Neumann laplacian with every solver, including AmgX on two fields and the structured multigrid (the default for GAMG on the box);
- OpenFOAM's error cases.

### First timings (release core, oracle systems, against serial OpenFOAM)

| Solve | EB_3D_coarse GPU | EB_3D_coarse OpenFOAM (1 core) | LasSim_1 GPU | LasSim_1 OpenFOAM (1 core) |
|---|---|---|---|---|
| DIC-PCG, ddt − laplacian | 526 ms | 1424 ms | 1510 ms | 3389 ms |
| AmgX vs GAMG, ddt − laplacian | 1064 ms | 5280 ms | 1699 ms | 4826 ms |
| DILU-PBiCGStab, transport | 1019 ms | 2078 ms | 2169 ms | 6054 ms |
| DIC-PCG, pressure-like | 539 ms | 1541 ms | 4256 ms | 18367 ms |
| AmgX vs GAMG, pressure-like | 1484 ms | 2053 ms | 2961 ms | 20591 ms |

These are far from the ≥5× vs 8-rank GAMG gate. Two causes are clear:
- **Memory traffic.** About 1 ms per Krylov iteration on 364k cells, because the solvers read the matrix through the face-indexed gather: about 190 bytes per cell per matrix-vector product.
- **Untuned AmgX.** It needs 6× OpenFOAM's iterations on the pressure system.

### Real systems from EB_3D_coarse

**Dump tools:**
- **`libgpuFVDump`** (`apps/gpuFVDump`): an lduMatrix solver named `dump`, loaded through `controlDict libs`, that wraps the case's own solver. It writes the system that solver is given, then calls it and times the call, leaving the log unchanged.
- **`scripts/dump_systems.sh`** runs the **unmodified** beamWeldFoam on a copy of a case in `~/gpuFV/reference` (niced, serial). It changes two keywords per fvSolution entry.
- **`gpuFVSolveDump`** solves the dumped systems with the engine, in run order. A field's solves share their AmgX hierarchy as they would in a run. It reports iterations, the true residual of both solutions, the difference, and wall times. Uploading the systems uses the new `Engine::uploadMatrix`.

**The run:** 60 time steps of EB_3D_coarse from t = 0, taking 162 s serial. Steps 5 and 60 were written: three p_rgh correctors and one Temperature solve each.

All 8 systems pass. The GPU converges, the true residual of the GPU solution is at OpenFOAM's level (≤ 1e-12), and the solutions agree within 4e-11.

| System (step 60) | OpenFOAM, serial | GPU |
|---|---|---|
| p_rgh corrector 1 | GAMG 24 it, 1014 ms | AmgX 37 it, 72 ms (110 ms with the hierarchy's resetup) |
| p_rgh corrector 2 | GAMG 9 it, 370 ms | AmgX 18 it, 39 ms |
| p_rgh corrector 3 | GAMG 2 it, 93 ms | AmgX 5 it, 11 ms |
| Temperature | DILU-PBiCGStab 2 it, 31 ms | DILU-PBiCGStab 2 it, 4.6 ms |

The CPU baseline is the same 60 steps run on 8 ranks (`dump_systems.sh ... 8`). The dump solver measures the solve times of the slowest processor. In this run, GAMG's parallel speedup over serial is only 2.7× on 364k cells.

| Per time step (step 60) | 8-rank OpenFOAM | GPU | GPU vs 8-rank |
|---|---|---|---|
| p_rgh, 3 correctors | 545 ms | 160 ms | **3.4×** |
| Temperature | 18.4 ms | 4.6 ms | 4.0× |

The ≥5× gate for p_rgh is **not met yet**: 3.4× here, and 3.8× after the AmgX tuning below. At these early steps the Temperature equation needs 1–2 iterations because the time step is tiny.

AmgX configurations compared on these systems (step 60, corrector 1; solve / with setup):

| Configuration | Iterations | Time |
|---|---|---|
| aggregation SIZE_2 + Jacobi | 53 | 191 / 241 ms |
| aggregation SIZE_2 + multicolour DILU | 33 | 600 / 703 ms |
| aggregation SIZE_4 + multicolour GS | 76 | 794 / 797 ms |
| aggregation SIZE_2 + multicolour GS | 56 | 829 / 973 ms |
| classical + multicolour GS | 37 | 333 / 382 ms |
| **classical + Jacobi** (now the default) | 37 | 72 / 110–128 ms |

AmgX's multicolour smoothers cost much more per iteration than Jacobi.

**Where a pressure step's time goes.** Measured with `GPUFV_AMGX_TIMING=1`, step 60, about 170 ms in total:

| Part | Time | Share |
|---|---|---|
| Hierarchy resetup (corrector 1) | 50 ms | 29% |
| AMG V-cycles | 83 ms (1.3–1.5 ms per cycle, 364k unknowns) | 48% |
| gpuFV's FCG loop (matrix-vector product, reductions, synchronisation) | 36 ms (about 0.6 ms per iteration) | 21% |

**Classical AMG variants.** These were run on a second dump with consecutive steps 56–60, scored by p_rgh time per step (three correctors, first solves as in a run), mean over steps 57–60:

| Variant | Per step | Corrector-1 iterations (GAMG: 24) |
|---|---|---|
| aggressive_levels 2 (previous default) | 160 ms | 37.8 |
| aggressive_levels 2, 2+2 sweeps | 190 ms | 31.8 |
| **aggressive_levels 1** (now the default) | **145 ms** | 27.0 |
| no aggressive coarsening | 245 ms | 18.0 |
| strength threshold 0.5 | 194 ms | 44.0 |
| dense LU coarse solve (2000 rows) | 169 ms | 37.8 |

At 145 ms per step against measured 8-rank GAMG (545 ms), p_rgh is **3.8×** faster.

**Hierarchy reuse across steps does not pay at these steps.** `GPUFV_AMGX_REUSE=N` keeps a hierarchy for N matrix changes. Skipping the resetup saves about 45 ms per step, but corrector 1 then needs 52–68 iterations instead of about 38, which costs as much. The time step still grows by up to 20% per step here, so reuse may help at constant Δt (the melting regime). Off by default.

**Single precision does not help.** AmgX 2.5 refuses its mixed modes (`dDFI`) with CUDA ≥ 10.1. A fully single-precision cycle (`dFFI`) was only about 10% faster per cycle, because per-level overhead dominates at this size, not bandwidth. It also stalled the 1e-12 solves: no convergence in 1000 iterations on corrector 1. The hierarchy stays in double precision.

### Melting regime, from the user's own EB_3D_coarse run

The user ran the tutorial on 6 ranks to t = 0.06, half the plate, in about 67 h. The run is in `~/OpenFOAM/gustavodominoni-13/beamWeldFoam/tutorials/EB_3D_coarse` and is only read: its fields are reconstructed every 1 ms to 0.059, and its settings are identical to `cases/EB_3D_coarse`.

**CPU baseline.** The time-step index and Δt in each write's `uniform/time`, plus the write timestamps, give a steady **0.92 s per time step on 6 ranks**: about 4,400 steps per ms, Δt ≈ 2e-7 s, limited by Courant numbers. `build/userrun_timing.sh` extracts this. The solver log was not kept.

**Systems.** `START_TIME=0.059 scripts/dump_systems.sh ...` restarts the unmodified beamWeldFoam from the t = 0.059 state copied into `reference/`:
- per step: 6 ε-corrector iterations, so 6 Temperature solves, and 3 p_rgh solves;
- 14 systems from 2 steps, all pass in `gpuFVSolveDump`.

**Solution differences.** These reach 2e-6 relative for Temperature and 2e-7 for p_rgh, in cells that the normalised residual barely weights:
- Temperature: gas cells, diagonal about 5e-5 of the mean;
- p_rgh: solid cells under Darcy damping, diagonal about 1e-12 of the mean.

Both solutions meet OpenFOAM's convergence test. Any other OpenFOAM preconditioner would differ the same way.

**Speed in this regime, per time step:**

| | 6-rank OpenFOAM (same restart) | Serial OpenFOAM | GPU |
|---|---|---|---|
| p_rgh, 3 correctors | 385–427 ms | 1217 ms | 208 ms (116 + 49 + 43; GAMG 13/11/8 it, AmgX 27/22/19 it) |
| Temperature, 6 solves | 35–45 ms | 71 ms | about 17 ms |

In the regime that matters, the GPU is only about **2× faster than the 6-rank CPU** for both solves. Here GAMG needs fewer iterations than at t ≈ 0, while AmgX still needs about twice as many, at about 2 ms each on 364k cells.

The rest of the CPU step (MULES, assembly, properties, heat source) is about 0.48 s of the 0.92 s. Moving it to the GPU leaves the pressure solve as the bottleneck of the whole-step speedup.

### Structured geometric multigrid (2026-10-06)

EB_3D_coarse and LasSim_1 are single blockMesh blocks, so the pressure multigrid can be geometric (the Phase 8 idea, brought forward for the solver only). `linsolve/StructuredMg`:
- **Levels.** 2×2×2 aggregation of the block; a direction with one cell is not coarsened. The coarse operators are Galerkin products with piecewise-constant prolongation, which keeps them 7-point. Each level stores its matrix by direction: the coefficients to the +x, +y, +z neighbours, and for asymmetric matrices those of the neighbours' rows back. EB_3D_coarse has 6 levels, 45×45×180 down to 2×2×6.
- **Setup every solve.** The fine level is read from the face coefficients (blockMesh numbering), and each coarse level is built from the finer one by one gather kernel. The coarsest level (at most 64 cells) is inverted densely in one block. That is a few kernels, against AmgX's resetup of about 50 ms per step.
- **Cycle.** V-cycle with red-black Gauss-Seidel: 3 sweeps red→black before the coarse correction, 3 black→red after it, so the cycle is symmetric. The coarse correction is scaled by 1.5: piecewise-constant prolongation under-corrects. A K-cycle (two flexible-CG steps on the coarse levels) is available but off: it saved only about 7% of the iterations.
- **Outer loop.** The same flexible CG as for AmgX, with OpenFOAM's convergence test, entirely on the device. Its matrix-vector product uses the multigrid's fine-level coefficients.
- **Selection.** GAMG entries use it when the mesh is a single structured block (`UnstructuredMesh::structuredBlock`, independent of the structured operator backend) and the matrix is symmetric; otherwise AmgX. `gpuMultigrid auto` (default), `structured` or `AmgX` in the fvSolution entry overrides; OpenFOAM ignores the keyword.
- **Tuning knobs** (environment): `GPUFV_GMG_PRE`, `GPUFV_GMG_POST`, `GPUFV_GMG_SCALE`, `GPUFV_GMG_KCYCLE`; `GPUFV_GMG_TIMING=1` prints each solve's time.

**Dumped EB_3D_coarse p_rgh systems**, idle GPU. "Min" is the fastest of 5 repeats: for AmgX it excludes the hierarchy setup, because the repeats reuse it, so a run adds about 50 ms per step.

| Systems | OpenFOAM serial GAMG | AmgX (min) | GMG (min) | GMG with 2+2 sweeps |
|---|---|---|---|---|
| t = 0.059, 2 steps × 3 correctors | 66 it, 2524 ms | 138 it, 335 ms | **90 it, 141 ms** | 120 it, 145 ms |
| steps 56–60 from t = 0, 5 steps × 3 | 174 it, 7177 ms | 220 it, 577 ms | **134 it, 299 ms** | |
| steps 5 and 60, 2 steps × 3 | 54 it, 2334 ms | 71 it | 45 it | |

All systems pass: GPU converged, true residual ≤ 1e-12 like OpenFOAM's, solutions within 2e-7 (the Darcy-damped cells, as before). GMG needs fewer iterations than OpenFOAM's GAMG at early steps, and about 1.4× as many in the melting regime.

**Per time step, p_rgh (3 correctors):**

| | 6-rank OpenFOAM | AmgX (with setup) | GMG |
|---|---|---|---|
| Melting regime (t = 0.059) | 385–427 ms | about 210 ms | **about 71 ms: 5.4–6.0×** |
| Steps 56–60 | 545 ms (8 ranks, step 60) | about 165 ms | **about 60 ms** |

**Oracle.** The "GAMG" solves now take the default (GMG on the single-block meshes graded, twoD and EB_3D_coarse; AmgX on snappy), and a "GAMG.AmgX" entry keeps AmgX checked everywhere. All pass on the 4 meshes × backends × cores (385 checks release, 393 bitwise). On EB_3D_coarse, iterations GMG / AmgX / OpenFOAM GAMG: 23 / 30 / 146 (ddt − laplacian) and 22 / 31 / 52 (laplacian + reference). The AmgX counts in the iteration table above predate the AmgX scaling and tuning.

With GMG the p_rgh gate (≥ 5×) is met on EB_3D_coarse. A GMG iteration costs about 1.5 ms on 364k cells. Most of it is the finest level's 12 half-sweeps: memory-bound, each reads every array at stride 2.

### Findings

- **Multicolour symGS.** With two colours, the backward pass repeats only one colour. Red-black symGS therefore behaves like forward Gauss-Seidel, and on laplacian-dominated systems it converges far more slowly than OpenFOAM's cell-order sweep. The LasSim_1 synthetic T system had a residual of 5.7e-6 vs 4.7e-10 after 5000 sweeps. beamWeldFoam uses symGS only for the alpha equation. That equation is ddt-dominated (alpha Courant ≤ 0.1), so a few sweeps converge either way. To revisit in Phase 7.
- **Multicolour DIC/DILU** take 1.3–2× OpenFOAM's iterations: red-black ordering weakens the incomplete factorisation.

### Next

1. **The ≥5× gate for p_rgh.** With the structured geometric multigrid (below) the GPU reaches it on EB_3D_coarse in the melting regime against the user's 6-rank configuration. Remaining levers, for meshes and margins:
   - **The smoother's memory traffic** dominates a GMG iteration: red-black sweeps read every array at stride 2. Colour-split coefficient storage, single-precision smoother coefficients (the outer FCG stays double), or fewer sweeps on the finest level.
   - **AmgX's own Krylov loop**, for meshes that are not a single block. It would drop the per-cycle upload, download and synchronisation of gpuFV's FCG. OpenFOAM's test can be kept: an L1 norm with an absolute threshold, the system scaled by 1/(tolerance·normFactor).
   - **The FCG loop**: fused reductions, fewer launches.
   - **The gate's definition.** It was set for LasSim_1's p_rgh (1.35M cells) against 8 ranks. It still needs to be measured on dumped LasSim_1-size systems.
2. **Temperature** (not gated): about 2× the 6-rank CPU in the melting regime, 6 multicolour-DILU solves per step.
3. **Events.** Solver performance in the event stream, now that the session runs solvers (Phase 4).

## Phase 4: single-phase transient PISO (gates met, 2026-10-07)

**Gates:**
- Fields within 1e-8 of OpenFOAM after 100 steps: about 1e-12, both against foamRun as installed (with `emulatePackageTranspose`) and against OpenFOAM's sources.
- ≥10× on the 1M-cell cavity: 10.3–11.0× vs serial OpenFOAM with default settings, 11.7× with `gpuSweeps 1`.
- Ghia Re 100/1000 and Poiseuille agree with the references to the discretization error, identically to OpenFOAM.
- Full suite after the solver changes: ALL PASSED.

Decided by the user (2026-10-07):
- The GPU follows OpenFOAM's sources for the transpose by default (`emulatePackageTranspose` stays available for comparisons with existing runs).
- The alpha symGS stays red-black and is measured against the damBreak gate (docs/phase5-plan.md).

**Cause of the package bug, confirmed:**
- `T(fvc::grad(U))` reuses the temporary's storage, so the transpose runs in place.
- The element loop (`TFOR_ALL_F_OP_F_FUNC`, FieldM.H) reads and writes through `__restrict__` pointers (ListLoopM.H). In place they alias: undefined behaviour.
- The package's compiled loop, vectorised two tensors at a time, writes the new xy before reading the old xy for yx in the first tensor of each pair.
- The same package function is correct when it cannot reuse its argument: 0 of 400 cells wrong, against every second cell in place.
- The compiler version and flags of the package are not recorded in its libraries.

**Done:**
- Engine API (`core/src/EngineAlgebra.cu`):
  - `fieldOp`: GeometricField algebra on internal and boundary values (negate, scale, reciprocal, add, subtract, multiply, a − b·c, dev2(T(·)), Sf·linearInterpolate);
  - `assignValues` with a patch mask, for OpenFOAM's assignment (assignable patches only) and constrainHbyA;
  - `copyMatrix`;
  - `adjustPhi`;
  - Courant number and continuity errors.
- Session: the `incompressibleFluid` solver module (`session/incompressibleFluidModule.C`), a port of OpenFOAM 13's module for laminar Stokes flow on a static mesh. It follows OpenFOAM's PISO sequence, solver-dictionary rules (UFinal, p/pFinal) and log lines. `Session::ensureFlux` creates phi as OpenFOAM does (linearInterpolate(U) & Sf). Not supported yet, refused with an error: nOuterCorrectors > 1, consistent, p field relaxation, fixedFluxPressure, turbulence, fvModels, fvConstraints, MRF, dynamic meshes.
- Test: `tests/run_piso.sh [steps] [nu]` builds a laminar cavity from the tutorial (20×20, Δt 0.005, momentum predictor on), runs `foamRun` and `gpuFVRun`, and compares U, p and phi (`tests/compare_fields.py`). Two comparisons, each gated at 1e-8 (see the package bug below):
  - **package:** `foamRun` as installed against the GPU with `GPU { emulatePackageTranspose yes; }`;
  - **source:** `foamRun` with `tests/sourceT` preloaded (OpenFOAM as its sources specify) against the GPU's default.
- **Accuracy gate met (2026-10-07):**

  | Case | package: rel U / p / phi | source: rel U / p / phi |
  |---|---|---|
  | Re 100, 100 steps | 2.2e-13 / 3.3e-12 / 2.2e-13 | 1.2e-13 / 1.8e-12 / 1.2e-13 |
  | Re 1000, 400 steps | 3.2e-13 / 2.0e-12 / 3.4e-13 | 5.8e-13 / 2.9e-12 / 6.3e-13 |

- Full suite after the transpose change (2026-10-07): ALL PASSED.
  - Unit tests: 2539 assertions, both builds.
  - Session checks: 3 cases.
  - API test: 71 checks.
  - Oracle: 5 meshes, both backends, 385 checks with tolerance and 393 bitwise.
  - Isolation check.
- **Benchmarks** (2026-10-07, `benchmarks/`):
  - **Ghia et al. (1982), cavity 128×128** (`benchmarks/cavity/run_ghia.sh`). Largest deviation from Ghia's centreline velocities, as a fraction of the lid speed:

    | Re | Simulated time, steps | GPU (u / v) | OpenFOAM, sources | OpenFOAM, package as installed |
    |---|---|---|---|---|
    | 100 | 3 s, 7680 | 0.0048 / 0.0091 | 0.0048 / 0.0091 | 0.055 / 0.059 |
    | 1000 | 12 s, 30720 | 0.0032 / 0.0125 | 0.0032 / 0.0125 | not run |

    - GPU vs OpenFOAM (sources), with solver tolerance 1e-8 and relTol 0.01: U 2.8e-9 / p 2.2e-8 at Re 100; U 5.0e-10 / p 5.4e-9 at Re 1000.
    - The package's transpose bug puts the solution 10× further from Ghia.
  - **Poiseuille, 200×20** (`benchmarks/poiseuille/run_poiseuille.sh`):
    - GPU and OpenFOAM (sources) agree to 2.4e-11 in U and 1.0e-10 in p.
    - Both deviate from the analytic profile by 3.7e-3 of 1.5. The centre-line velocity is 1.4925; that is the discretization error on 20 cells.
  - **Speedup, 3-D cavity 100³ = 1M cells** (`benchmarks/cavity/run_speedup.sh`):
    - Setup: Re 100, 30 steps; p GAMG 1e-6/0.05 (GPU: geometric multigrid); U smoothSolver symGaussSeidel 1e-5; mean wall time per step after step 10; idle machine.

    | Run | s/step | GPU speedup |
    |---|---|---|
    | GPU | 0.298 | – |
    | OpenFOAM serial | 2.383 | **8.0×** |
    | OpenFOAM, 6 ranks | 1.108 | **3.7×** |

    - That first measurement (0.298 s/step) missed the gate. Per GPU step: the momentum stage (assembly and 3 U solves of 11–13 multicolour symGS sweeps each) about 150 ms; pressure corrector 1 about 55 ms (4–5 GMG iterations); corrector 2 about 77 ms (10 iterations).
  - **Speedup after the solver work (2026-10-07):**
    - Changes:
      - `smoothSolver` sweeps all components of a vector equation in one pass over the shared off-diagonal coefficients, with one fused residual and one synchronisation per sweep (`linsolve::solveSmoothComponents`).
      - On a single structured block the sweep and residual address the neighbours by the block numbering instead of the cell-face lists.
      - Both keep each component's own sweeps, residuals and convergence with the same arithmetic in the same order. They are **bit-identical** to the per-component solves: `build/fusedcheck.sh` compares fields with tolerance 0 and the solver log lines. Debug switches: `GPUFV_SOLVE_COMPONENTS_SEPARATELY`, `GPUFV_NO_BLOCK_SMOOTH`.
      - New GPU-only solver control `gpuSweeps` (GMG sweeps before and after the coarse correction; default 3, tuned on VOF p_rgh). The cavity's smooth-coefficient pressure equation is fastest with 1.
    - Results, same benchmark, idle machine (the CPU runs vary by about 10% between runs: serial 2.21–2.38 s, 6 ranks 1.11–1.28 s):

      | GPU setting | GPU s/step | vs serial | vs 6 ranks |
      |---|---|---|---|
      | default | 0.216 | **10.3×** (11.0× against 2.38) | 5.9× |
      | `gpuSweeps 1` | 0.189 | **11.7×** | 6.8× |

    - The ≥10× gate is met with the default settings, with little margin.
    - Stage times per step now, default settings (`GPUFV_STAGE_TIMING=1` prints them, synchronising after each stage):

      | Stage | ms |
      |---|---|
      | U solve | about 50 |
      | U assembly | about 30, of which the vector laplacian with its non-orthogonal correction (three component gradients, as OpenFOAM computes it) is 13 |
      | p solves | about 35 + 50 (4.7–6 ms per GMG iteration) |
      | pEqn assembly | 8–12 per corrector |
    - Remaining levers:
      - **Device allocations per step:** every `FvMatrix` owns up to 8 `DeviceBuffer`s (`cudaMalloc` on creation, `cudaFree` on destruction, and `cudaFree` synchronises the device). A PISO step creates and destroys about 7 matrices: about 40 allocations and 40 synchronising frees per step. Likely the main part of the small-case overhead (about 20 ms/step at 16k cells). Fix: recycle destroyed matrices in the engine (same mesh, same sizes), or a stream-ordered or caching allocator.
      - The FCG/V-cycle overhead outside the smoother (about 3 ms per iteration).
      - The corrected-laplacian gradients.
      - Kernel launch counts.
  - **Small cases are slower on the GPU:**
    - 16k-cell cavity: 22 ms/step (the GPU partly shared with the oracle) vs 12 ms/step for serial OpenFOAM.
    - Poiseuille's converged steps do 0 solver iterations and still take about 30 ms, so this is per-step overhead (launches and synchronisations), still to be profiled.

**Found: the installed OpenFOAM package computes the viscous stress correction wrongly.** This was the 12% difference between the GPU and foamRun.
- `momentumTransportModel::divDevTauCorr` evaluates `dev2(T(fvc::grad(U)))`. `fvc::grad(U)` returns a temporary, which `T()` reuses and transposes in place.
- The package's compiled `Foam::T<volMesh, Field>(const tmp<volTensorField>&)` (`libincompressibleMomentumTransportModels.so`) handles the internal field in pairs of cells (2k, 2k+1). In the first cell of each pair, `yx` keeps the input's `yx` instead of taking `xy`. All other components, an unpaired last cell and the boundary values are transposed correctly.
  - Presumably the pairwise vectorised loop reads an element it has already overwritten, which the `__restrict__` pointers of OpenFOAM's list loops allow the compiler to assume cannot happen.
  - Mapped with distinct values on 400- and 441-cell meshes.
  - Calling that function through `dlsym` reproduces foamRun's UEqn to 6e-36.
- A header-compiled `T()` (built with or without `-march=x86-64-v3`) is correct. Executables that instantiate it with default visibility, as the probe and `gpuFVOracle` do, interpose it for every library. That is why OpenFOAM inside the probe matched the GPU.
- Effect on the cavity: U changes by 12% (Re 100, 100 steps) and 14% (Re 1000, 400 steps).
- **GPU:**
  - `FieldOp::dev2TransposeCompat` reproduces the package's result.
  - The session selects it with `GPU { emulatePackageTranspose yes; }` in fvSolution. By default the GPU follows the sources.
  - `tests/sourceT` (`libgpuFVSourceT`, used with `LD_PRELOAD`) gives foamRun the transpose the sources specify.
- `dev2` on a reused tmp is not affected: the package's in-place `dev2` agrees per element to round-off.
- Tools: `build/p4probe/` (OpenFOAM's solver in a probe executable; `PROBE_FLAGS` for compile flags; the package's `T` and `dev2` are called by mangled name through `dlsym`), `build/p4probe.sh`, `build/p4maps21.sh`.

- **beamWeldFoam is affected:**
  - Seven package libraries define the symbol (the momentum transport libraries and libatmosphericModels); the user's libraries do not.
  - A one-step EB_3D_coarse run with `LD_DEBUG=bindings` (`build/p4bind.sh`) binds `libincompressibleMomentumTransportModels.so`'s call to its own buggy copy.
  - beamWeldFoam's momentum equation uses `divDevTau(U)` → `DivDevTau(rho, U)` → the same `dev2(T(fvc::grad(U)))`.
  - So the user's CPU results (EB_3D_coarse, LasSim_1) include this error in the viscous stress, even with `momentumPredictor no`, because the UEqn feeds rAU and HbyA.
  - For Phases 5 and 6, reproducing those runs needs `emulatePackageTranspose`.

**Next:**
1. Decide with the user which behaviour is the default for beamWeldFoam on the GPU: the package's (matches their existing runs) or the sources' (correct). Consider reporting the bug upstream: compiler or OpenFOAM, `__restrict__` with an aliased in-place `T()`.
2. Oracle with hidden visibility: **done (2026-10-07).**
   - `build/oracleHidden` (the same `gpuFVOracle.C`, `-fvisibility=hidden -fvisibility-inlines-hidden`) exports 2 weak symbols instead of 1286, so the package libraries run their own compiled templates.
   - On graded, twoD, snappy and EB_3D_coarse (unstructured backend), both cores pass every check: 385 with tolerance, 393 bitwise.
   - So the package's compiled operators equal the header code bit for bit for everything the oracle covers, and the earlier oracle results stand. The `T()` bug is outside the oracle's operator set.
   - To do: make hidden visibility the default for `apps/gpuFVOracle`, and consider it for `libgpuFVSession`, whose host-side OpenFOAM calls may also interpose the package's code.
3. Phase 4 speed gate: met (10.3–11.0× vs serial with defaults, 11.7× with `gpuSweeps 1`). Further speed work belongs to Phase 7 (levers listed under the benchmarks).

## Phase 5: two-phase VOF (started 2026-10-07)

Plan: `docs/phase5-plan.md`; alpha-step spec: `docs/phase5-alpha-spec.md`.

**Engine operators of the alpha step (core/src/EngineAlgebra.cu):**
- `Engine::mulesCorrect` (MulesCall): MULES::limitCorr + MULES::correct for a volume fraction with uniform bounds and the default controls.
  - Per cell, gathers in ascending face order (OpenFOAM's face loops as they reach a cell).
  - Ternary min/max.
  - The unfused field-algebra forms: SuCorr = (V·rΔt)·α; bounds V·(rΔt·ψ) − SuCorr; α = (rΔt·α − ∫phiCorr/V)/rΔt.
  - The outlet test on non-coupled boundary faces.
- `Engine::interfaceCompression` (InterfaceCompressionCall): the face values of "interfaceCompression vanLeer cAlpha".
  - vanLeer through the engine's limited interpolation.
  - The compression term with one rounded operation per factor, zero on boundary faces.
  - maxMin(0, 1).
- `Engine::interfaceNormal` (InterfaceNormalCall): interfaceProperties::calculateK's nHatf and K.
- `adjustPhi`'s small/vSmall are now OpenFOAM 13's (DBL_EPSILON, DBL_MIN; they were 1e-15, 1e-300).

**Oracle** (`gpuFVOracle`, hidden visibility):
- **MULES::correct:** bitwise in both cores on twoD, graded and snappy, both backends. The limiter acts: 367 of 565, 1472 of 2584 internal faces limited. The reference is OpenFOAM's limitCorr/correct compiled into the oracle; checking the package's libtwoPhaseSolver instance is Q3.
- **interfaceCompression:** bitwise against the package's compiled scheme (run-time selected from libinterfaceCompression) on twoD, graded and snappy.
- **Q1 answered:** the scheme's linear interpolate vff is the fused form. With the unfused form, 26 and 77 faces differ by 1 ulp.
- **MULES tolerance and early exit** (2026-10-08, commit 9c7ac5c; MulesCall.tolerance, spec Q12): bitwise on twoD, graded and snappy for `nLimiterIter 5`, `MULES { nIter 10; tolerance 1e-2; }` and tolerance 1e-4. The tolerance cases stop after 6 to 9 of the 10 passes, as OpenFOAM's do.

**The incompressibleVoF module** (2026-10-08, commit 1a83a63; `session/incompressibleVoFModule.C`):
- **What it runs:** alphaPredictor (MULESCorr predictor with hard-wired Euler + upwind, nCorrectors × [interfaceCompression flux, MULES, ½-relaxation from the second corrector], calculateK); mixture.correct (ρ, ν with clamped α); rhoPhi; the VoF momentum assembly (ddt(ρ,U), div(rhoPhi,U), DivDevTau(ρ,U), relax); the p_rgh correctors (phig, constrainPressure, the negated laplacian, phi = phiHbyA + flux, U from reconstruct, p = p_rgh + ρgh).
- **New in the core:**
  - the prghTotalPressure boundary condition (totalPressure's ρ branch − ρ_b·ghf; ghf from OpenFOAM on the host);
  - `Engine::constrainPressure` (the fixedFluxPressure gradient);
  - field ops oneMinus, divide, clamp01.
- **ρ_0:** in step 1 a copy of ρ after mixture.correct (H20); from step 2 on, ρ before it.
- **alphaCoNum:** on the device (`Engine::interfaceCourantNumber`, commit 5c08f45), within about 1e-9 of OpenFOAM's; the "Phase-1 volume fraction" log lines come from `Engine::volumeFractionStats`.
- **Alpha sub-cycling** (commit ac5b082): Δt/n, the weight (Δt/n)/Δt, the ddt's old value per sub-cycle, alpha_0 restored after.
- **Not supported yet (refused):** alpha sub-cycling, MULESCorr no, alphaApplyPrevCorr, nOuterCorrectors > 1, non-orthogonal correctors, p_rgh needing a reference, contact angles, turbulence, momentumPredictor yes.

**damBreak against foamRun** (`tests/run_dambreak.sh`, foamRun with tests/sourceT, 2268 cells):
- **Tight solvers** (p_rgh PCG DIC 1e-12 relTol 0, alpha symGS 1e-12), 80 steps to t = 0.2:
  - the Δt sequence is identical;
  - every field is within 1.1e-7 relative: α 1.5e-8, U 1.1e-7, p_rgh 1.2e-8, p 8e-10, phi 9.9e-8.
  - **The 1e-6 gate is met** for 80 steps (the gate asks for 50).
- **The tutorial's own solver settings** (p_rgh relTol 0.05, alpha 1e-8): α 6e-3, U 2.6e-2, p_rgh 4e-3 after 80 steps. These are differences between iterates stopped at a 5% relative tolerance by different preconditioners (multicolour DIC and red-black symGS on the GPU): the gate cannot be met that way (spec Q10, H35).
- **3 alpha sub-cycles** (`DAMBREAK_SUBCYCLES=3`): 82 steps, all fields within 6.2e-7, identical Δt.
- **Other gate items** (written every step, tight): α in [−3.6e-18, 1 + 1.2e-11] (OpenFOAM [−8.5e-19, 1 + 9.7e-12]); volume change per step at most 3.5e-12 (OpenFOAM 3.5e-12). Both met.
- **Speed:** on 2268 cells the GPU is slower (8.9 s vs 0.74 s for 80 steps), as expected for a tiny mesh. GPUFV_STAGE_TIMING shows the three p_rgh solves take about 74 of 85 ms per step: multicolour DIC-PCG needs about 150 iterations (OpenFOAM's sequential DIC about 80), about 160 µs each, dominated by synchronisation on this mesh size. Every other stage is under 2 ms.

**Static droplet** (`benchmarks/droplet/run_droplet.sh`; 2-D, 80 × 80, R = 0.01, σ = 0.07, no gravity, tight solvers):
- At t = 0.05 (508 steps) the GPU and foamRun give the same jump, 6.182633 Pa, and the same largest velocity, 0.194 m/s; p within 2.5e-7, U within 2e-5 (an oscillating droplet).
- Both are 11.7% below σ/R = 7 Pa at t = 0.05: the droplet has not settled (capillary time about 0.1 s). The 1% criterion needs a longer run (and possibly a finer mesh), for OpenFOAM as for the GPU.

- OpenFOAM alone continued to t = 0.3 stays 11–13% low with about 0.2 m/s spurious currents: at water/air properties the Laplace number is about 1.4e6, where CSF's parasitic currents are strong. The plan's 1% criterion needs a better-posed droplet (higher viscosity, finer mesh); GPU = CPU is the check that holds.

**Rising bubble** (`benchmarks/risingBubble/run_bubble.sh`; Hysing et al. 2009 case 1, h = 1/40, a closed box, tight solvers; commit 7076490 added closed domains: pressureReference, adjustPhi, the p/p_rgh re-referencing):
- At t = 0.5 (261 steps): every field within 1.4e-8 of foamRun; centroid y 0.5523122649 and rise velocity 0.1907614944 on both, identical to all 10 printed digits.
- OpenFOAM alone to t = 3 (this resolution): centroid y 1.0635 (Hysing 1.0813, −1.6%), largest rise velocity about 0.236 near t = 1 (Hysing 0.2417 at t = 0.921).
- **GPU to t = 3 (2026-10-08, user-approved):**
  - 1511 steps on both.
  - Centroid y 1.0634986629, rise velocity 0.1847421017 and gas area 0.1975 are identical to foamRun in every printed digit.
  - All fields agree within 3.2e-9 relative.
  - Timing: GPU 178 s (0.113 s/step), foamRun 17.5 s. This 3,200-cell 2-D mesh is far below the GPU's useful size.

**EB_3D_coarse's boundary conditions** (slip, pressureInletOutletVelocity, fixedFluxPressure, totalPressure, zeroGradient, fixedGradient) are all supported by the VoF path.

### Reference case (decision 2026-10-05)

From Phase 3 on, the primary comparison case is the beamWeldFoam tutorial EB_3D_coarse (364,500 cells, same solver settings as LasSim_1), not LasSim_1, whose setup is not a trustworthy reference. This applies to:
- the solver acceptance systems (dumped `p_rgh` and Temperature matrices);
- the CPU speed baseline;
- the Phase 6 validation.

Since 2026-10-08, LasSim_1 is out of every suite default (the user's request); the scripts still take it by name. EB_3D_coarse references now exist: the dump runs (steps 60 and 61 from t = 0) and the melting restart from the user's t = 0.059 (`reference/EB_3D_coarse_melt`).

## Phase 6: beamWeldFoam (started 2026-10-08)

Spec: `docs/phase6-beamweld-spec.md` (H46–H67, Q15–Q22; details and numbers in its Status section).

**The GPU beamWeldFoam solver** (`gpuFVRun -solver beamWeldFoam`, `session/beamWeldFoamModule.H`) is derived from the incompressibleVoF port through virtual hooks. Its parts:
- properties, mask and masked gh/ghf;
- heat source;
- Darcy, Marangoni and recoil terms;
- thermal step with the ε-corrector loop;
- `phig` and p with rhok;
- correctPhi at construction;
- write-time diagnostics.

Each piece is checked against beamWeldFoam on EB_3D_coarse:
- **Pointwise physics** (`apps/gpuFVBeamCheck`, `tests/run_beam_check.sh`):
  - The check covers a heating step (61) and a melting step (t ≈ 0.059).
  - Properties are bitwise and the heat source is within 1 ulp.
  - The relaxed Temperature matrix is bitwise against OpenFOAM's (source within 1 ulp in the melting step).
  - The ε loop takes the same 6 iterations.
  - With both linear solvers at 1e-16, T agrees with an OpenFOAM replica to 6.5e-12.
- **One full step from the melting restart** (`tests/run_beam_step.sh`): with tight solvers, U 1.5e-8, T 5.8e-10, p_rgh 2e-11. At the case's tolerances U is 1e-5 off (the solvers' stopping points).
- **60 steps from t = 0** (`tests/run_beam_from0.sh`): α and ε bitwise, T 2e-10, p_rgh 6e-11 against foamRun's step 60.
- All three are in run_all, and the full suite passed on 2026-10-08 (d9eea6c).
- **The Stefan gate** (`tests/run_stefan.sh`, below) is in run_all too. The full suite passed on 2026-10-09 (6f350ee + the gate) in 13.5 min.

**Engine fix:** FMA contraction in fvMatrix relax and the source updates (release build).

**Validation (b)/(d), first pass: 1 ms of melting against the user's CPU run** (`benchmarks/EB_3D_coarse/run_gpu_1ms.sh` + `compare_1ms.sh`, `tools/meltpool.py`; user-approved, 2026-10-08):
- The GPU restarts from the user's 0.058 and runs to 0.059: 4838 steps in 1054 s (0.234 s/step). ε iterations: 6 in 4726 steps, 7 in 111, 8 in 1.
- Melt-pool metrics against the user's 6-rank 0.059 (cell size 0.067 × 0.067 × 0.033 mm):
  - molten cells 5810 vs 5809 (ε > 0.5) and 6084 vs 6085 (T > Tsolidus);
  - depth, width and length equal or within one cell (ε: depth 1.800 = 1.800 mm, width 1.067 vs 1.000, length 3.000 vs 2.967);
  - peak T 3756.3 vs 3726.7 K (+0.8%).
- Point fields differ strongly by then (U up to 43 m/s): the Marangoni-driven melt flow decorrelates over 4,800 steps, and the GPU run restarted at 0.058 (H48) while the CPU run did not. The metrics are the gate, as planned.
- The plan's 1% on fusion-zone width and depth is below this mesh's resolution (1 cell = 3.7% of depth, 6.7% of width). The fusionZone field was added on 2026-10-09 (below).
- Speed: about 4.2× the user's 6-rank run over the same window (0.92 s/step).

**First speed number, melting regime** (`benchmarks/EB_3D_coarse/run_gpu_melt.sh`; GPU only, from the user's t = 0.059, 2026-10-08):
- 195 steps at **0.235 s/step**. 194 steps took 6 ε iterations and one took 7. p_rgh took 10–22 GMG iterations (mean 15.4).
- The run is stable, and Courant max is 0.14.
- CPU references: 0.92 s/step on 6 ranks (the user's run), so about 3.9× faster; about 5 s/step serial, so about 21× faster.
- First version, untuned: host syncs per ε iteration, the heat-source count readback, solver residual checks.
- The script stops at the next multiple of the step count in the absolute time index (writeControl timeStep with stopAt nextWrite).
- **Where the time goes** (`GPUFV_STAGE_TIMING=1`, 15 steps, ~226 ms/step in timed stages; the timing itself adds syncs):

| Stage | ms/step |
|---|---|
| p_rgh solves (3 × GMG, ~15 iterations) | 74 |
| p_rgh assembly | 20 |
| p_rgh: phi, U, p | 11 |
| α step (3 sub-cycles: MULESCorr predictor, compression flux, MULES, interface) | 59 |
| Thermal step (TEqnConst + 6 ε iterations) | 42 |
| Momentum assembly | 16.5 |
| Properties and heat source | 3.4 |
| Mixture, rhoPhi | 0.8 |

- Pressure and α together take about three quarters of the step: those are the targets for Phase 7. The pressure targets are fewer GMG iterations and AmgX tuning; the α target is fusing the MULES passes.

**Validation (c): the 1-D Stefan problem** (`cases/stefan1D`, `benchmarks/stefan1D/run_cpu.sh` + `run_gpu.sh`, `tools/stefan.py`; 2026-10-09):
- **Case:** a 4 mm slab, 200 × 1 × 1 cells (dx 20 µm, empty sides), metal only (α = 1), the EB_3D_coarse metal with solid properties = liquid ones (ρ 4500, cp 1100, κ 35, L 3.6e5), the case's 55 K mushy range (Ts 1878, Tl 1933 K). No beam, no gravity, β = 0. Initially T = Ts; the wall at x = 0 is at Tl + 300 K. Fixed Δt 1e-5 s, 4000 steps to 0.04 s; the front crosses ~32 cells.
- **Analytic references:**
  - the exact similarity solution of the model's enthalpy method with its linear mushy range (a liquid region plus an erfc mushy region; λ = 0.5224);
  - the classic one-phase Neumann solution with Tm at mid-mushy (λ = 0.6202), which ignores the mushy range.
- **Results** (front = ε1 = 0.5, interpolated between cell centres):
  - Against the exact solution: within 0.31% at 10 cells, ≤ 0.07% from 20 cells on; T profile within 0.15 K (rms 0.025 K over a 355 K range).
  - Against classic Neumann: −3.5% throughout, the cost of collapsing the 55 K mushy range, not a numerical error.
  - GPU vs foamRun: front identical to 6 digits, T within 5.5e-7 K, ε within 8e-9; U and p_rgh stay exactly 0 on both. ε iterations: 6–8 per step (mean 6.18), same distribution on both.
- **Speed:** 200 cells are far too few for the GPU: 106–117 s for 4000 steps (~27 ms/step) against 7–10 s serial on the CPU (1.8 ms/step). An nsys trace shows ~85% of the step is host time in CUDA API calls (1,636 kernel launches and 321 blocking readbacks per step; details in `docs/phase7-plan.md`). It is a fixed per-step cost that does not shrink with the mesh, and Phase 7's P5 item.

**fusionZone and Tmax** (2026-10-09; gpuFV additions, not in beamWeldFoam):
- `fusionZone` = running max of α1·ε1 (ε1 is 1 in the gas, so the metal's liquid fraction); `Tmax` = running max of T. Both are maxima since the run's start time (written fields; created with 0 when the start time has none) and are updated after each thermal step.
- `tools/meltpool.py` reports the fusion zone by both (fusionZone > 0.5; Tmax > Tsolidus in the current metal).
- 20 steps from the user's 0.059: fusion zone 5807 cells vs 5805 molten now; bounding boxes equal.

**Small items (2026-10-09):**
- The ε log line now has foamRun's mean residual (V-weighted mean of |Δε| of the last iteration): `Correcting epsilon1: 6 iterations, mean residual = 7.21669e-14, max residual = 4.68161e-10` vs foamRun's 7.21667e-14 in the tight restart step, max residual identical. The 1.8e-6 relative difference is the step's ε difference (≤ 1e-14, the size of the |Δε| being averaged), not the summation order.
- The heat-source deposit count is no longer read back each step (one sync less); `BeamHeatSourceCall::count` turns it on (gpuFVBeamCheck).
- Gates unchanged: beam check, tight step and 60 steps from t = 0 all pass with the same numbers.

**Not supported yet:** damperSwitch, writeDiagnostics off, parallel runs, starting from a time with a moving mesh.

## Phase 7: performance (started 2026-10-09)

Plan, measurements and results: `docs/phase7-plan.md` (§8).
- P0: event-based stage profiling (`GPUFV_STAGE_TIMING=N`, no added syncs), NVTX marks and `tools/nsys_stages.py` (CUDA API calls per stage), `benchmarks/EB_3D_coarse/profile_melt.sh`, A/B bitwise check `ab_melt.sh`.
- Done, bitwise identical: GMG V-cycle as a CUDA graph; no device allocations in the time loop; no heat-source readback.
- EB_3D_coarse melting: **0.235 → 0.212–0.218 s/step** (4.2–4.3× the user's 6-rank run). Launches per step 5,294 → 2,155. The pressure solve is now bandwidth-bound; next: FP32 V-cycle experiment, α and thermal fusion.

**Next:**
1. Phase 7 (performance), after reviewing `docs/phase7-plan.md` with the user.
2. Still open from the plan's Phase 6 list: the case schema and `tools/gpufv-case`, runtime-modifiable heat-source parameters through commands, and (e) the full LasSim_1 against the experiment (the case first needs fixing, per the user).

## Phase 9: the second metal (metal B)

beamWeldFoam's optional second metal (the user's PR #4 at `f6c23dc`) runs on the GPU.
- **What it adds:** a case with `constant/physicalProperties.metalB` and `alpha.metalB` gets:
  - metal B transported within phase 1;
  - per-cell mixed properties;
  - Raoult's-law evaporation;
  - solutal Marangoni flow;
  - metal B's surface tension.
- **Single metal:** without those files the solver is bitwise identical to before.
- **Documents:**
  - plan: `docs/phase9-metalB-plan.md`, `docs/phase9-metalB-gpu-port.md`;
  - expression-level specs: `docs/phase9-metalB-spec-partA.md`, `-partB.md`;
  - decisions, checks and results: `docs/phase9-metalB-spec.md` (§6);
  - the model: `docs/phase9-metalB-model-description.md`.
- **CPU reference:** `tools/metalB_reference/` builds it from PR #4, renamed (`foamRun -solver beamWeldFoamMetalB`). It also holds the checks and the test case generator (`make_coarse_dissimilar.sh`: EB_3D_coarse with two plates joined along the beam path).
- **Validation:**
  - 60 steps from t = 0 within 1e-8 of the CPU reference (in `tests/run_all.sh`);
  - a 1-step restart from a 1 ms two-metal state within 1e-9 to 1e-11;
  - speed-ups off/on bitwise identical.
- **Speed:** about +6 % per step over one metal on the same state, plus steps where the ε loop reaches its cap (§6 of the spec).
