# Plan: `gpuFV`, a CUDA finite-volume solver built on OpenFOAM's logic. First target: beamWeldFoam on the GPU

## Context

**Why.** Your `LasSim_1` case runs `beamWeldFoam`, an OpenFOAM-13 `foamRun` module. It models VOF metal/gas flow with enthalpy-porosity melting, Marangoni flow, recoil pressure, evaporative cooling, Boussinesq buoyancy and a moving Gaussian beam. The mesh is 75×75×240 = **1.35M hex cells**, with `maxDeltaT 4e-7` and `endTime 0.105`, which means at least 262,500 time steps. The `processor0/0.001 … 0.007` write timestamps in WSL show **~2 h 42 min wall time per 1 ms simulated on 8 MPI ranks**. At that rate the full run takes **~12 days**. Calibrating against experimental fusion zones (`extract_melted_zone.py`, `AreaZF.csv`, `runs/`) needs many runs, so solver speed is the bottleneck.

**Goal.** Build a GPU-native solver in the style of Fluent GPU, where the whole time step stays on the GPU and nothing goes back to the CPU each step. It should:
- reproduce beamWeldFoam (the OF-13 module) to round-off precision;
- run the same case directory unchanged;
- generalize later;
- be structured so that **a graphical UI can be added on top later** without reworking the engine.

**Decisions confirmed with you:**
- Scope is beamWeldFoam first.
- The core uses unstructured OpenFOAM `polyMesh`, designed so that a structured fast path can be added later as a solver option.
- **NVIDIA AmgX** handles the pressure solve; custom CUDA kernels handle everything else.
- The engine is UI-ready from the start (stable API, events, commands, schema); the UI itself comes later.
- I (Claude) build it phase by phase, each phase closing on objective acceptance tests. You approve the system-level steps (sudo installs, driver changes).
- The language is **CUDA C++**. It is the fastest and easiest option for NVIDIA hardware: mature CUB/Thrust/cuSPARSE/AmgX libraries, Nsight profilers, and `__device__` lambdas that read like OpenFOAM's `forAll`.

## Verified environment facts

| Item | Value | Implication |
|---|---|---|
| GPU | RTX 2000 Ada Laptop, 8 GB GDDR6 (~256 GB/s), sm_89. nvidia-smi reports a 30 W power cap | Memory-bandwidth bound. **FP64 runs at 1/64 of FP32 speed**, so precision strategy matters (see below). VRAM caps the mesh at ~3–4M cells in FP64 |
| Driver | 552.74 (CUDA ≤ 12.4) | Use CUDA toolkit 12.4 unless the Windows driver is updated |
| WSL | Ubuntu-26.04, OpenFOAM 13 at `/opt/openfoam13` (Int32/DP), beamWeldFoam source at `~/OpenFOAM/gustavodominoni-13/beamWeldFoam` | Build and run inside WSL, next to OpenFOAM |
| Compilers | g++ 15.2 (default), g++-13/14 and cmake 4.2 available through apt | CUDA 12.4 accepts host GCC ≤ 13, so set `CMAKE_CUDA_HOST_COMPILER=g++-13` |
| Host | Core Ultra 9 185H (16C/22T), 15.5 GB RAM; WSL sees ~7 GB | Raise `memory=` in `%UserProfile%\.wslconfig` (e.g. 12GB) |

## Isolation from your existing work (hard rule for the whole build)

Everything lives in **one dedicated folder, `~/gpuFV` in WSL** (from Windows: `\\wsl$\Ubuntu-26.04\home\gustavodominoni\gpuFV`). It sits beside, never inside, your current work. Nothing the build does may change how your existing tools behave.

| Your existing thing | Rule |
|---|---|
| `~/OpenFOAM/gustavodominoni-13/` (beamWeldFoam source and lib, `simulations/LasSim_1`) | **Read-only for me.** No files written there, and beamWeldFoam is never rebuilt. `foamRun -solver beamWeldFoam` keeps working exactly as today |
| `$FOAM_USER_LIBBIN` / `$FOAM_USER_APPBIN` | **Not used.** All wmake targets (session lib, `gpuFVRun`, `gpuFVOracle`, `beamWeldFoamDump`) set their own `LIB =`/`EXE =` to `~/gpuFV/platforms/<arch>/{lib,bin}`. The instrumented `beamWeldFoamDump` is a renamed copy that builds into the same place |
| Windows `Documents\TestProject` (LasSim_1, `extract_melted_zone.py`, `runs/`) | **Read-only for me.** Cases are copied into `~/gpuFV/cases/`, and the original `LasSim_1` stays untouched |
| `/opt/openfoam13`, system GCC 15 | Unchanged. No `update-alternatives` changes. g++-13 is installed side by side and used only through `CMAKE_CUDA_HOST_COMPILER` |
| Shell environment (`~/.bashrc`, OpenFOAM `etc/bashrc`) | Unchanged. A project-only `~/gpuFV/etc/env.sh` sets CUDA, AmgX and venv paths, and is sourced only when working on gpuFV |
| Python on Windows (your melted-zone tool) | Unchanged. gpuFV's Python tooling uses its own venv, `~/gpuFV/.venv` |
| Third-party libraries | AmgX, Catch2 and similar are built from source into `~/gpuFV/third_party/install`, never `/usr/local` |
| System-level installs (only with your approval) | CUDA toolkit installed side by side under `/usr/local/cuda-12.x`; it does not affect OpenFOAM. The Windows driver update (Option A) and the `.wslconfig` memory change are optional and asked for separately |
| Your CPU and GPU time | Long CPU runs (baseline, references) and GPU benchmarks start only when you say so. CPU runs use `nice -n 19` with a rank count you choose, so your machine stays usable |

Removing gpuFV entirely means deleting `~/gpuFV` (plus, optionally, uninstalling the CUDA toolkit package).

## Inventory: what LasSim_1 actually needs (initial scope)

- **Schemes**
  - `ddt`: Euler.
  - `grad`: Gauss linear.
  - `div`: `div(rhoPhi,U)` linearUpwind grad(U); `div(phi,alpha)` interfaceCompression vanLeer 1; divDevTau term Gauss linear; `div((interpolate(cp)*rhoPhi),Temperature)` upwind; `div(rhoPhi,epsilon1)` linear.
  - `laplacian`: Gauss linear corrected. Interpolation linear. snGrad corrected.
- **Solution controls**
  - alpha: MULESCorr yes, nAlphaCorr 2, nAlphaSubCycles 3, nLimiterIter 5, smoothSolver symGS.
  - p_rgh: GAMG, tolerance 1e-12, relTol 0.
  - T: PBiCGStab/DILU, 1e-12.
  - PIMPLE: nOuter 1, nCorr 3, nNonOrth 0, **momentumPredictor no**.
  - Relaxation: `equations ".*" 0.99`.
  - MELTING: minTempCorrector 1, maxTempCorrector 100, plus the heat-source parameters.
- **Boundary conditions**
  - U: `slip`, `pressureInletOutletVelocity`.
  - p_rgh: `fixedFluxPressure`, `totalPressure`.
  - alpha: `zeroGradient`, `inletOutlet`.
  - T: `zeroGradient`, `fixedGradient`.
  - Fields are written in **binary** format.
- **Time control:** maxCo 0.2, maxAlphaCo 0.1, maxDeltaT 4e-7, adjustableRunTime writes every 1e-3.
- **Not used:** fvModels, fvConstraints, MRF, mesh motion, turbulence. Stub these out; the session raises a fatal error if any is present.

## Key architecture decisions

1. **Whole-step GPU residency.** All fields, matrices, and the AMG hierarchy live on the GPU for the entire run. The host syncs only for:
   - the Δt reduction (one 16-byte copy per step);
   - Krylov and ε-loop convergence checks;
   - write times;
   - UI or telemetry snapshots at the interval the user chooses.
2. **Three layers: engine core, session, frontends.**
   - **Core** (`libgpuFVcore`): the CUDA numerics. It has no OpenFOAM headers and no UI code.
   - **Session** (`libgpuFVSession`): links OpenFOAM 13 and uses it for dictionaries, `polyMesh`/geometry, binary field I/O, decomposition and restarts. It **owns the time loop** (a port of `foamRun`'s loop with identical semantics), the event bus, the command channel, run manifests and live extractions. Everything is exposed through **one stable, versioned C API** (`gpufv.h`).
   - **Frontends**: only thin clients of that C API. The first is the `gpuFVRun` CLI (`gpuFVRun -case LasSim_1`, which reads `solver beamWeldGPU;` from controlDict or takes `-solver`). Later: Python bindings, then a UI. A `foamRun` compatibility shim is optional later.

   Using OpenFOAM for I/O gives identical mesh geometry by construction, no format parser to write, an unchanged workflow (blockMesh, setFields, decomposePar, ParaView), and **CPU-vs-GPU "oracle" tests in the same process**.
3. **Mesh backend is a compile-time policy** (`UnstructuredMesh` now, `StructuredMesh` later). See the structured fast-path seam.
4. **The engine is UI-ready from day 1.** It provides an API, a structured event stream, a command channel, a case schema with validation, live extractions and run manifests. See the UI-readiness seam.
5. **Fused pointwise kernels.** OpenFOAM evaluates one field expression at a time and creates many temporaries. gpuFV computes all the cell-local physics of a stage in one pass, for example cp, κ, Ts, Tl, L, β and ρk in a single kernel. This is a major part of the speedup.
6. **Deterministic gather-based assembly.**
   - The pattern is a face kernel that writes a surface field, followed by a cell kernel that gathers over a per-cell face list sorted by face index.
   - It uses no floating-point atomics, so runs are reproducible bit for bit.
   - In an "oracle build" (`--fmad=false`), the summation order matches OpenFOAM's face loops exactly, so operators can match OpenFOAM to the last bit.
7. **Precision.**
   - State and assembly stay in FP64 in the first version, so correctness comes first.
   - Mixed mode (Phase 7) moves the AmgX hierarchy to FP32 (`dDFI` mode) and lets the FP64 outer flexible-Krylov solver reach the 1e-12-class tolerances. Selected transcendental-heavy kernels (pVap, Qv, beam) move to FP32 only after validation.
   - Datacenter GPUs (A100/H100) run full FP64 at full speed.
8. **OpenFOAM solver-control semantics are kept.**
   - Residuals use OpenFOAM's normalized residual (`lduMatrix::solver::normFactor`), with the same tolerance, relTol, maxIter and minIter.
   - Solver log lines use OpenFOAM's format (generated from the event stream), so `foamLog` and your existing tools keep working.
   - The `fvSolution` names are mapped: GAMG → FCG with an AmgX preconditioner; PCG/PBiCGStab → own Krylov with multicolour DIC/DILU or Jacobi; smoothSolver symGS → multicolour symmetric Gauss-Seidel.
9. **License.** The project ports GPL-3 logic (OpenFOAM, beamWeldFoam), so release `gpuFV` as GPL-3. AmgX is BSD and is linked dynamically.

## Architecture

```
 Frontends:  gpuFVRun CLI (first) │ Python bindings (later) │ UI: local web / desktop (later)
                 │        stable C API gpufv.h  +  event stream  +  command channel
 ┌───────────────▼─────────────────────────────────────────────────────────┐
 │ Session layer  libgpuFVSession  (wmake, links OpenFOAM 13)               │
 │  case load/validate (OF I/O + schema) · time loop (foamRun semantics) ·  │
 │  event bus (JSONL file, callbacks, OF-format text log) · commands ·      │
 │  run manifest · live extractions (slices, metrics, probes) · writes      │
 │  gpuFVOracle utility (CPU fvc/fvm vs GPU, same process)                  │
 └───────────────┬─────────────────────────────────────────────────────────┘
                 │ internal plain-C++ API (POD structs + opaque handles; no OF, no CUDA types)
 ┌───────────────▼─────────────────────────────────────────────────────────┐
 │ gpuFV core  libgpuFVcore  (CMake + nvcc, CUDA C++17)                     │
 │  solvers/   PisoCore<M>, VoFSolver<M>, BeamWeldSolver<M>                 │
 │  physics/   backend-independent __host__ __device__ functors             │
 │  vof/       MULES limiter/correct, interfaceCompression, CSF             │
 │  fvc/ fvm/  operators, FvMatrix<M> (A, H, flux, relax)                   │
 │  linsolve/  FP64 Krylov, MC-GS/DILU/Jacobi, AmgX wrapper                 │
 │  extract/   GPU-side slices, reductions/metrics, probes                  │
 │  fields/ bc/ SoA device fields, boundary functors                        │
 │  mesh/      UnstructuredMesh (now) · StructuredMesh (Phase 8)            │
 │  device/    arena, parallel_for, CUB reductions, graphs, checks          │
 └─────────────────────────────────────────────────────────────────────────┘
 OpenFOAM case dir (unchanged) ⇄ session I/O · ParaView · extract_melted_zone.py
```

### Repository layout (`~/gpuFV` on WSL ext4, its own git repo; not on `/mnt/c`, which is far slower for builds)

```
gpuFV/
  etc/env.sh                 project-only environment (CUDA, AmgX, venv, platforms paths)
  platforms/<arch>/{lib,bin} all build outputs (never FOAM_USER_LIBBIN/APPBIN)
  third_party/{src,install}  AmgX, Catch2, ... built locally
  .venv/                     Python tooling venv
  cases/                     copies of LasSim_1 / EB_3D_coarse for development
  reference/                 CPU baseline and reference runs (copies, not your originals)
  CMakeLists.txt, cmake/ (FindAmgX, CUDA arch 89 default; 80/90 options; ORACLE/MIXED options)
  core/include/gpufv/        internal plain-C++ API between core and session
  core/src/{device,mesh,fields,bc,fvc,fvm,linsolve,vof,physics,extract,solvers,time}/
  session/                   libgpuFVSession (wmake): loop, I/O, events, commands, manifests
  api/gpufv.h                stable, versioned C API (the only thing frontends see)
  apps/gpuFVRun/             CLI frontend
  apps/gpuFVOracle/, apps/beamWeldFoamDump/
  schemas/                   JSON Schemas: case inputs, events, commands, run manifest
  tools/gpufv-case/          Python: create/edit OpenFOAM cases from a JSON spec
  python/                    (later) pybind11 bindings over api/gpufv.h
  ui/                        (later) UI frontend
  tests/{unit,oracle,api,cases}/   benchmarks/{cavity,damBreak,droplet,risingBubble,stefan,EB_3D_coarse,LasSim_1}/
  docs/{baseline.md,porting-notes.md,performance.md,api.md}
```

### Core data model

- **Mesh (`UnstructuredMesh`)**
  - Built from the `fvMesh`: owner and neighbour arrays (int32) and the patch list.
  - Geometry is copied straight from OpenFOAM: C, V, Cf, Sf, magSf, interpolation weights, deltaCoeffs, nonOrthDeltaCoeffs and nonOrthCorrectionVectors.
  - Derived once on the host:
    - a cell→face CSR list with ±1 signs, sorted by ascending face id;
    - the matrix CSR sparsity, plus face→(upper, lower) slot and cell→diagonal slot maps;
    - a greedy multicolouring (2 colours on hex meshes);
    - per-cell inverse `Σ Sf⊗Sf/|Sf|` tensors for `fvc::reconstruct`;
    - the **heat-source column CSR**, a port of `buildCellColumns`.
  - Optional RCM renumbering for snappy meshes, off by default, with permutation on upload and download.
- **Fields**
  - `VolField<T>` stores SoA device arrays: a vector is 3 arrays, a tensor is 9.
  - All boundary-face values live in **one contiguous array** with per-patch offsets, so a single kernel evaluates every BC.
  - `SurfaceField<T>` stores all nFaces values contiguously.
  - Old-time values are kept in ring buffers, swapped by pointer. Each field has an explicit old-time policy, plus a prevIter copy.
  - Temporaries come from a pool arena. Debug builds assert that no device allocation happens inside the time loop.
  - **Fields are registered by name** in a registry with name, dimensions, type and location. The session, writes, extractions and the future UI field picker all address fields through it.
- **Boundary conditions**
  - Each BC is a device functor providing `evaluate()` and the four OpenFOAM coefficient functions (value/gradient × internal/boundary coeffs).
  - Per-face dispatch uses a type id.
  - Needed now: zeroGradient, fixedValue, fixedGradient, calculated, slip, inletOutlet, pressureInletOutletVelocity, fixedFluxPressure, totalPressure; plus empty, symmetryPlane and noSlip for the test cases.
  - Coupled BCs (cyclic, processor) are designed in as halo patches and implemented in Phase 9.
- **`FvMatrix<M>`**
  - The assembly API is face-based: `addFace(f, lower, upper)`, `addDiag`, `addSource`, which keeps assembly kernels independent of the backend.
  - Storage is CSR for unstructured meshes. Boundary internal and boundary coefficients are kept separately, as in OpenFOAM, so `A()`, `H()`, `H1()`, `flux()`, `relax()` and `setReference()` are exact ports of `fvMatrix.C`.
  - Vector equations share one coefficient set, with 3 sources and per-component boundary coefficients.
- **Operators.** Implement only what is needed, choosing the scheme at run time through a string → enum → templated kernel switch (no device-side virtual calls).
  - `fvc`: grad (scalar→vector, vector→tensor), interpolate, snGrad, div(ssf), div(phi,f), flux, reconstruct, ddt, `ddtCorr` (port of `EulerDdtScheme::fvcDdtPhiCorr`), average, dotInterpolate.
  - `fvm`: ddt(ρ,ψ), div (upwind, linearUpwind, vanLeer, implemented as implicit upwind plus deferred correction exactly as in OpenFOAM), laplacian (volume or surface γ, corrected), Sp, SuSp, Su.
- **Linear solvers**
  - FP64 PCG, FCG and PBiCGStab, with the convergence check every *N* iterations (configurable) to avoid syncs.
  - Preconditioners: Jacobi, multicolour symmetric GS, multicolour DIC/DILU, and an AmgX V-cycle.
  - AmgX workflow: `upload_all` once, `replace_coefficients` plus a single `resetup` per time step (all 3 PISO correctors share the same matrix), and optional hierarchy reuse across steps.
- **Time control.** Port of `foamRun/setDeltaT.C` and the VoF `maxDeltaT`/Courant logic. CoNum and alphaCoNum (for 0.01 < α < 0.99) come from one fused reduction.
- **Execution model**
  - `parallel_for(n, [=] __device__ (int i){…})` helpers compiled with `--extended-lambda`.
  - One main stream, plus a side stream for writes and extractions.
  - CUDA Graphs for the fixed per-step sequence. Conditional (while) graph nodes, available from CUDA 12.3, keep convergence loops on the device.
  - `CUDA_CHECK` wraps every call, and a debug NaN/Inf scanner runs after each stage (the equivalent of FOAM_SIGFPE). Errors become structured events with codes.
- **Configuration.** `controlDict` uses `solver beamWeldGPU;`. Everything else is read unchanged, and `fvSolution` gains a new subdictionary:
  ```
  GPU { device 0; meshBackend auto; precision double; deterministic yes;
        cudaGraphs no; residualCheckInterval 5; amgx "system/amgx_p_rgh.json";
        events { file yes; interval 1; } extract { interval 1e-4; slices (...); probes (...); } }
  ```

### Structured fast-path seam (built in from day 1, implemented in Phase 8)

1. **Every operator, `FvMatrix<M>`, field and solver is templated on the mesh backend `M`.** The only runtime switch is at solver construction (`meshBackend unstructured | structured | auto`), which instantiates for example `BeamWeldSolver<StructuredMesh>`.
2. **The backend contract is a documented C++20 `concept FvMeshBackend`.** It covers:
   - counts;
   - `forEachCell`, `forEachInternalFace(f, own, nei)`, `forEachBoundaryFace`;
   - signed iteration over `cellFaces(c)`;
   - geometry accessors (C, V, Sf, magSf, Cf, w, deltaCoeffs, non-orthogonal vectors);
   - `columns()` for the beam ray trace, and `colouring()`.

   The unstructured backend reads arrays. The structured backend computes everything from (i,j,k) and 1-D coordinate arrays, so graded meshes are also supported.
3. **Physics lives in backend-independent `__host__ __device__` pointwise functors** that take values, not indices. These cover properties, Darcy, Marangoni projection, recoil, evaporation and its linearization, latent linearization, beam intensity and the ε update. Both backends reuse them unchanged.
4. **Assembly goes through the face-based API, so only matrix storage differs.** The unstructured backend uses CSR; the structured backend uses 7-diagonal DIA.
5. **The linear-solver interface is shared.** The structured backend can first hand CSR to AmgX, which always works, and later switch to geometric multigrid.
6. **Structured cell numbering equals blockMesh order** (i fastest), so no field permutation is needed on I/O.
7. **A minimal test-only structured backend (grad + laplacian) exists from Phase 2,** and oracle tests are parameterized by backend. This keeps the seam honest.

### UI-readiness seam (built in from day 1, UI itself in Phase 11)

The goal is that adding a UI later only means writing a new frontend. Nothing in the core or session changes.

1. **Stable C API (`api/gpufv.h`), versioned with semver and an ABI check in tests.**
   - Uses an opaque `gpufv_session*`.
   - Lifecycle: `create`, `load_case`, `validate`, `initialize`, `step(n)`, `run_async`, `pause`, `resume`, `stop`, `request_write`, `destroy`.
   - Access: `get_status`, `get_param`/`set_param`, `list_fields`, `get_field`, `get_slice`, `get_metrics`, `subscribe(callback)`.
   - A C ABI makes Python (pybind11/ctypes), C#/.NET, Qt or a local web server equally easy to bolt on.
   - The CLI uses only this API, which proves it is complete.
2. **Threading model.**
   - `run_async` runs the time loop on a worker thread that owns the CUDA context.
   - Status and metric queries are lock-free reads of double-buffered snapshots.
   - Commands are queued and applied only at step boundaries (safe points).
   - A UI never blocks the solver, and the solver never waits on a UI.
3. **Structured event stream** (one schema in `schemas/events.json`; sinks are a `log.gpuFV.jsonl` file, in-process callbacks, and the OpenFOAM-format text log).
   - Per step: time, Δt, Co/alphaCo, initial/final residuals and iterations for each equation, ε-loop count and residual, α volume, energy balance, s/step, ETA, GPU memory, clock and temperature.
   - Also emitted: write events, warnings and errors with stable codes.
   - Events are batched and asynchronous, with a target overhead under 1% of step time.
   - A UI plots live by subscribing to events instead of parsing logs.
4. **Command channel.** Commands: pause, resume, stop, write-now, change endTime or writeInterval, and update runtime-modifiable parameters (MELTING heat-source parameters, maxCo, maxDeltaT), each with validation and an acknowledgement event.
   - In process, commands go through the API.
   - Out of process, they first come through a polled command file (`system/gpuFVControl`, JSON), later through a local WebSocket/gRPC endpoint on the session.
5. **Case schema and structured validation.**
   - `schemas/case.json` (JSON Schema) describes every input the solver reads, with units, ranges, defaults and help text: both phase materials, beam/heat-source parameters, BCs, numerics, GPU options.
   - Validation returns a list of `{dict path, severity, message}` diagnostics instead of only FatalError text, so UI forms and inline errors can be generated from it.
   - `tools/gpufv-case` (Python) creates and edits OpenFOAM cases from a JSON spec (domain and cell counts, substrate box, materials, beam path). A future "new case" wizard reuses it.
6. **Live extractions without full writes.**
   - At a chosen interval, the GPU computes small products:
     - plane slices, for example the transverse fusion-zone cross-section at the beam position;
     - a surface temperature map;
     - melt-pool metrics: depth, width, length, volume, peak T;
     - probes.
   - Output is compact binary or VTK plus JSON. This feeds a UI viewer and your calibration workflow, replacing screenshot-based extraction.
7. **Runs as first-class records.**
   - Every run writes a `run.json` manifest: case hash, all parameters, solver version and git SHA, GPU, timings, final metrics and status. It follows the style of your existing `runs/<timestamp>/run.json`.
   - A run-history or compare view, and a calibration sweep runner (parameter grid → many runs → metrics table), only need to read these manifests.
8. **Headless first, with UI technology chosen in Phase 11.** The engine has no UI dependencies. Likely options:
   - a local web app (FastAPI/WebSocket server over the Python bindings, browser frontend with vtk.js/three.js, usable from Windows through WSL's localhost forwarding);
   - a ParaView plugin or Qt desktop app.

   All of them consume the same API, events, schema and manifests.

## beamWeldFoam → GPU mapping (one time step, following the OpenFOAM-13 call order)

| # | OpenFOAM call | GPU implementation | Host sync |
|---|---|---|---|
| 1 | `setDeltaT/adjustDeltaT` + VoF `maxDeltaT` | 1 fused Co/alphaCo reduction. The host applies OpenFOAM's damping formula and write-time alignment | 16 B per step |
| 2 | `preSolve`, `runTime++` (store old times); apply queued commands | Ring-buffer pointer swaps | – |
| 3 | `twoPhaseSolver::alphaPredictor`: 3 subcycles × [MULESCorr implicit-upwind solve → 2 × (vanLeer + interfaceCompression flux → `MULES::correct` with 5 limiter iterations; 2nd corrector ½-relaxed) → `correctInterface`] | Upwind assembly + MC-symGS. Fused high-order-flux kernel (grad α → face normals → limiter → compression). MULES face/cell passes. Curvature K = −div(n̂f). Subcycle flux accumulation | Krylov checks |
| 4 | `incompressibleVoF::prePredictor` | Fused mixture kernel (ρ, μ) + rhoPhi face kernel | – |
| 5 | `gradAlpha1_`, `updateProperties` (cp, κ, Ts, Tl, L, β, ρk, `fvc::average` ε-mask, masked gh/ghf) | Gather grad. **1 fused property kernel.** Average gather. Mask + gh kernel. ghf face kernel | – |
| 6 | `updateHeatSource` (column ray trace) | Zero kernel + column kernel (1 thread per (x,z) column, coalesced over x). beamIntensity as a `__device__` function | – |
| 7 | `momentumPredictor`: DC, Marangoni, pVap; UEqn assembly; relax 0.99 (no solve, since momentumPredictor is off) | Fused pointwise kernel. Tensor grad U. Face assembly → CSR + 3 RHS. Relax kernel | – |
| 8 | `thermophysicalPredictor`: viscous dissipation, TEqnConst, ε-corrector loop (≤ maxTCorr+1) | Build TEqnConst once. Per iteration: 1 fused pointwise kernel (TRHS, Qv, Tcorr, phaseChange, latent/evaporation linearization), copy-add, BiCGStab, fused ε-update + max-residual | 1 scalar per iteration (later moved into a device-side loop) |
| 9 | `pressureCorrector`: rAU, rAUf, phig; 3 × [HbyA, phiHbyA + ddtCorr, constrainPressure, laplacian solve, phi, U reconstruct, p] | AmgX coefficient replace + resetup once per step. About 6 kernels per corrector + FCG/AmgX | Krylov checks |
| 10 | `postSolve` / write / events | Async D2H into the OpenFOAM fields only at write times. Write-only diagnostics (BeamProfile, nneps1, Num_divU) are computed only then. Extractions and the per-step event go out on the side stream | Write or extraction times only |

### Porting-fidelity traps (each one gets an oracle test)

1. **`rhoCp(rho*cp_)` and `rhophicp` are temporaries.** As a result, `fvm::ddt(rhoCp,T)` uses the current rhoCp as its "old" value, and `fvc::ddt(rhoCp)` is ≡ 0. Reproduce this exactly. Any fix becomes an explicit opt-in physics flag.
2. **OpenFOAM stores a field's old time only from its first `oldTime()` call.** For example, in step 1 the old value of ρ is the post-alpha value. Model this per field, or run oracle comparisons from step ≥ 2.
3. **`".*" 0.99` also matches `UFinal`/`TemperatureFinal`**, so relaxation is active on the final iteration. `fvMatrix::relax` also enforces diagonal dominance. Port it exactly.
4. **The ε loop runs up to `maxTCorr+1` iterations.** The residual is the global max of |Δε| and of the departure from equilibrium.
5. **gh/ghf are masked by `epsilon1mask`** (ghf through interpolate), and ρk = 1 − max(ε·β·(T−Ts), 0).
6. **Surface-tension force.** It equals (σK + interpolate(pVap))·snGrad α·interpolate(damper), and phig is built once per `pressureCorrector`, not once per PISO loop.
7. **Tolerances apply to OpenFOAM's normalized residual**, not to an L2 norm.
8. **Assignment and reference handling.** `p == …` assigns boundary values too. `needReference()` is false here because of totalPressure, but still implement it.
9. **Alpha subcycling** changes Δt and old-time handling within the subcycles. alphaPhi1 is accumulated with Δt_sub/Δt weights.
10. **Exact restarts** need `gradT` and `phi` written, because the momentum equation uses the previous step's gradT.

## Build order (each phase ends on its acceptance gate before the next starts)

**Phase 0: Setup, baseline, reference data**
- **Toolchain.** Requires sudo in WSL; I propose each command and you approve it.
  - (A) Preferred, if IT allows: update the Windows driver and use CUDA 12.8/12.9 with g++-14.
  - (B) Keep driver 552.74 and install `cuda-toolkit-12-4` from NVIDIA's `wsl-ubuntu` repo with g++-13. Never install a Linux driver inside WSL.
  - Build AmgX (latest 2.x) for sm_89 into `~/gpuFV/third_party/install`, with MPI off for now.
  - Install Nsight Systems/Compute and compute-sanitizer; Catch2 goes into `third_party`.
  - Write `etc/env.sh`. Confirm that a fresh shell without it still runs `foamRun -solver beamWeldFoam` on the EB_3D_coarse tutorial (in a copy) exactly as before.
  - Smoke tests: a hello kernel, and an AmgX Poisson solve.
- **CPU baseline with logs, in copies under `~/gpuFV/reference/`; started only when you say so.** The current `log.foamRun` is from an aborted serial start, and the 8-rank run left no log. Run LasSim_1 for 200 steps on 8 ranks and on 1 rank (`nice -n 19`), then record s/step, solver iterations and ε-corrector counts in `docs/baseline.md`.
- **Tolerance study (CPU only).** It is cheap and also speeds up your current runs.
  - p_rgh at tolerance 1e-12 with relTol 0 on all 3 correctors probably drives GAMG close to maxIter.
  - Test p_rgh 1e-8/0.01 with p_rghFinal 1e-9/0, and T 1e-10. Compare the fusion zone after 2 ms.
  - The result fixes the "fair comparison" settings for CPU vs GPU.
- **Reference data.**
  - Full EB_3D_coarse tutorial run.
  - LasSim_1 to 1 ms with writeInterval 1e-4 and diagnostics on.
  - A `beamWeldFoamDump` (instrumented copy) that writes every intermediate field and matrix of selected steps.
- **Accept when:**
  - toolchain and AmgX samples run, and baseline numbers are recorded;
  - nothing outside `~/gpuFV` changed apart from the approved system packages: `git status`/checksums of `~/OpenFOAM/gustavodominoni-13` are unchanged, and `$FOAM_USER_LIBBIN` is untouched.

**Phase 1: Core skeleton, session layer, C API**
- CMake project with device utilities (arena, `parallel_for`, CUB reductions, checks).
- `UnstructuredMesh` from the `fvMesh`, with all derived maps.
- Fields with the name registry, and the BC framework with the 9 LasSim BCs.
- `libgpuFVSession`:
  - creates Time and fvMesh through OpenFOAM;
  - runs the time loop with foamRun semantics;
  - provides the event bus (JSONL + OF-text sinks), the command-file channel (pause, stop, write-now) and the run manifest.
- First version of `api/gpufv.h` and the `gpuFVRun` CLI built only on it. Its step is a no-op: upload, then download at write time.
- **Accept when:**
  - the upload/download round trip is bitwise identical;
  - the column CSR equals the CPU `cellColumns_`;
  - Σ Sf ≈ 0 for every cell;
  - the API tests pass: lifecycle, async run with pause/resume/stop, events validated against the schema, manifest written.

**Phase 2: Operators, FvMatrix, oracle harness**
- All the fvc/fvm operators above, and FvMatrix with A/H/flux/relax/setReference.
- `gpuFVOracle` runs each operator on the CPU (fvc/fvm) and the GPU on the same fields. Test meshes:
  - LasSim_1;
  - a graded, non-orthogonal blockMesh;
  - a small snappyHexMesh polyhedral mesh;
  - a 2-D (empty) case.
- A test-only structured backend for grad and laplacian.
- **Accept when:**
  - the oracle build gives bitwise-identical interpolate, grad, div and laplacian assembly (diag, upper, lower, source, boundary coefficients);
  - the remaining operators agree within ≤ 1e-14 relative.

**Phase 3: Linear solvers**
- Krylov solvers, preconditioners and the AmgX wrapper, with the normalized residual.
- Solver-performance events, which produce the OpenFOAM-format log lines.
- **Accept when:**
  - GPU solutions of the dumped LasSim p_rgh and T systems agree with the CPU within tolerance-consistent bounds;
  - AmgX-FCG is ≥ 5× faster than 8-rank GAMG at the same normalized tolerance.

**Phase 4: Single-phase transient PISO**
- `incompressibleFluidGPU` solver, the laminar pimpleFoam equivalent: momentum predictor, PISO, ddtCorr, constrainHbyA and constrainPressure.
- Validation: lid-driven cavity at Re 100/1000 against Ghia et al. (1982) and against CPU fields, plus Poiseuille flow against the analytic solution.
- **Accept when:**
  - fields agree with the CPU within ≤ 1e-8 relative after 100 steps;
  - speedup is ≥ 10× on a 1M-cell cavity.

**Phase 5: Two-phase VOF**
- `incompressibleVoFGPU` solver:
  - alpha subcycling and MULESCorr with MULES correction and interfaceCompression;
  - mixture properties and rhoPhi;
  - CSF curvature and surface tension;
  - p_rgh with buoyancy;
  - the inletOutlet and totalPressure BCs;
  - the alpha Courant number.
- Validation: damBreak against CPU interFoam; a static droplet (Laplace jump σ/R within 1%, spurious currents of the same order as the CPU); the rising-bubble benchmark (Hysing et al. 2009, case 1).
- **Accept when:**
  - the first 50 steps agree with the CPU within ≤ 1e-6 relative;
  - α stays bounded in [0,1];
  - volume-fraction drift is ≤ 1e-10 relative per step.

**Phase 6: beamWeld physics, extractions, case schema**
- All the physics in the mapping table, the damper switches, write-time diagnostics and exact restarts.
- **New: `fusionZone` (running max of ε) and `Tmax` fields.** GPU-side extractions provide the fusion-zone cross-section slice and melt-pool metrics in `run.json` and in events. They feed `extract_melted_zone.py` and the calibration workflow.
- `schemas/case.json` for every beamWeld input, structured validation diagnostics, the `tools/gpufv-case` generator, and runtime-modifiable heat-source parameters through commands.
- **Validation:**
  - (a) Stage oracle against `beamWeldFoamDump`: ≤ 1e-10 relative after every stage.
  - (b) EB_3D_coarse: fusion-zone width and depth within 1% of the CPU.
  - (c) 1-D Stefan problem against the analytic solution.
  - (d) LasSim_1 first 1 ms against the CPU: melt-pool depth, width and length within 1–2%, peak T within 1%, energy-balance closure.
  - (e) Full LasSim_1 against the experiment through `extract_melted_zone.py`: Jaccard index at least as good as the CPU run.
- **Accept when:**
  - (a)–(d) pass;
  - a case regenerated by `gpufv-case` from LasSim_1's JSON spec reproduces the original bitwise;
  - the speedup is ≥ 5–8× over 8-rank CPU at identical tolerances (FP64, before tuning).

**Phase 7: Performance engineering**
- Driven by Nsight Systems/Compute:
  - kernel fusion (MULES passes, the ε loop);
  - CUDA Graphs, plus a device-side ε loop through conditional nodes;
  - fewer residual checks;
  - AmgX tuning (aggregation size, smoother, cycle, hierarchy reuse, FP32 `dDFI`);
  - validated selective FP32;
  - async writes and extractions with pinned buffers on the side stream.
- **Targets:**
  - streaming kernels at ≥ 70% of peak DRAM bandwidth;
  - the step graph-captured, or under ~300 launches;
  - event and extraction overhead under 1%;
  - **≥ 15–25× over 8-rank CPU**;
  - the full EB_3D_coarse tutorial (t = 0 to 0.12 s, ~550k steps) overnight on this laptop: ≤ ~12 h at 0.08 s/step, versus ~140 h on 6 CPU ranks (changed by the user on 2026-10-09 from "full LasSim_1 in under 24 h"; details in `docs/phase7-plan.md` §2).

**Phase 8: Structured fast-path add-on**
- `StructuredMesh` backend for single-block hex meshes, uniform or graded:
  - (i,j,k) arithmetic and 7-point DIA storage;
  - shared-memory stencil tiling;
  - geometric multigrid, with AmgX as the initial fallback.
- Auto-detection in the session (`meshBackend auto`).
- **Accept when:** every oracle test and benchmark agrees across backends within ≤ 1e-12, with an extra 1.5–2.5× on LasSim_1.

**Phase 9: Multi-GPU and datacenter GPUs**
- One MPI rank per GPU on top of OpenFOAM's decomposition. Processor patches become halo BCs.
- CUDA-aware MPI or NCCL, and distributed AmgX.
- The heat-source column minimum uses `MPI_Allreduce`, replacing `Pstream::listCombineGather`.
- sm_80/sm_90 builds. A100/H100 give full FP64 at 2–3.3 TB/s.
- Rank 0 aggregates events and commands, so the API is unchanged for frontends.

**Phase 10: Generalization**
- More schemes and BCs.
- Turbulence (k-ω SST, WALE).
- fvModels/fvConstraints.
- A standalone OF-format reader/writer for a native Windows build without OpenFOAM.
- More solvers and an optional `foamRun` compatibility shim.

**Phase 11: UI frontend (on top of the finished API)**
- pybind11 bindings over `gpufv.h`, then the chosen UI. Minimum feature set:
  - case setup forms generated from `case.json`, with inline validation;
  - run control (start, pause, stop, write-now, live parameter edits);
  - live plots of residuals, Δt, Courant and melt-pool metrics from events;
  - a slice and fusion-zone viewer from extractions;
  - run history and compare from manifests;
  - a calibration-sweep launcher.
- **Accept when:** a LasSim_1 run can be created, launched, monitored, adjusted and compared without touching the terminal, and the engine code needed no changes.

## Verification strategy (6 levels, all scripted)

1. **Unit tests** (core only, Catch2): kernels against simple host reference implementations. Run `tests/run_unit.sh`; compute-sanitizer memcheck/racecheck runs on small cases.
2. **Operator oracle** (`tests/run_oracle.sh`): GPU against OpenFOAM `fvc`/`fvm` in the same process. Runs on 4 meshes × both backends (once Phase 8 exists).
3. **Stage oracle:** GPU sub-step fields against the `beamWeldFoamDump` outputs at chosen steps.
4. **Case benchmarks** (`benchmarks/run_all.sh`): analytic, literature and CPU comparisons as listed per phase, plus conservation checks: α volume, energy balance, continuity errors.
5. **API contract tests** (`tests/api/`): a C and a Python client drive lifecycle, async runs and commands, and every event, command and manifest is validated against `schemas/`. The ABI and version check guards frontends.
6. **Performance regression:** s/step, achieved bandwidth and telemetry overhead per case, appended to `benchmarks/results.csv`.

## Performance model and expectations

- **CPU baseline:** ≈ 9,700 s per ms simulated on 8 ranks, which is ≈ 3.9 s/step if Δt sits at maxDeltaT. Phase 0 measures the real value.
- **Estimated GPU traffic per step** (FP64, 1.35M cells; a cell field is ≈ 11 MB and a face field ≈ 32 MB):

  | Stage | Traffic per step | Driven by |
  |---|---|---|
  | alpha / MULES | ≈ 8–10 GB | 3 subcycles × 2 correctors × 5 limiter iterations |
  | momentum assembly | ≈ 1 GB | – |
  | energy | ≈ 1–15 GB | ε-corrector count |
  | pressure | ≈ 10–40 GB | tolerance |
  | **Total** | **≈ 20–65 GB** | – |

  At ~200 GB/s achieved bandwidth that is 0.1–0.33 s/step, a bandwidth-bound ceiling of 12–40×. Expect ~5–10× in the first version and 15–25× after Phase 7.
- **Memory:** ≈ 2–2.5 GB for LasSim_1, which fits in 8 GB. The ceiling on this GPU is ≈ 3–4M cells (FP64) or more in mixed mode.
- **Laptop limits:** the 256 GB/s bus and the 30 W cap are the bounds here. A datacenter GPU would run this same code another ~5–8× faster.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Results drift from OpenFOAM through subtle semantics (old time, relax, BC update order) | Stage oracle, bitwise oracle build, and the trap list above |
| AmgX build or compatibility problems (CUDA/GCC versions) | Pin CUDA 12.x with g++-13/14. Keep AmgX behind an interface. Fallback: FCG + Chebyshev-Jacobi, or an in-house aggregation AMG |
| Low FP64 throughput on a consumer GPU | FP32 AMG hierarchy, validated selective FP32, production runs on datacenter GPUs |
| ε-loop solve count (up to 101 per step) | Warm-started Krylov, device-side loop, fewer convergence checks |
| API churn would break future frontends | Semver C API, ABI tests, schemas versioned with the API, and the CLI dogfooding the API from Phase 1 |
| Telemetry or UI slowing the solver | Asynchronous batched events, snapshot reads, safe-point commands, overhead tracked as a regression metric |
| 30 W power cap, thermal throttling, WDDM launch latency under WSL | Run on AC power with the high-performance plan. CUDA Graphs. Log clocks with nvidia-smi during benchmarks |
| 8 GB VRAM / 7 GB WSL RAM | Track a per-phase memory budget, alias fields, use mixed precision, raise `.wslconfig` memory |
| Managed corporate laptop (driver/toolkit installs) | Option B (CUDA 12.4) works with the current driver |
| Heat source requires a fixed-topology structured column mesh | Same restriction as the CPU solver. Columns are precomputed, and the session checks this |

## Reference sources to port from (the algorithm specification)

- **beamWeldFoam:** `~/OpenFOAM/gustavodominoni-13/beamWeldFoam/applications/solvers/beamWeldFoam/{beamWeldFoam,heatSource,updateProperties,momentumPredictor,thermophysicalPredictor,pressureCorrector}.C`
- **Time loop:** `/opt/openfoam13/applications/solvers/foamRun/{foamRun.C,setDeltaT.C}`. The session's time loop mirrors these.
- **VoF modules:** `/opt/openfoam13/applications/modules/{twoPhaseSolver/alphaPredictor.C,twoPhaseVoFSolver,VoFSolver,incompressibleVoF,fluidSolver}`
- **Finite-volume core,** under `/opt/openfoam13/src/finiteVolume/`:
  - `fvMatrices/fvMatrix/fvMatrix.C`
  - `fvMatrices/solvers/MULES/{MULESTemplates.C,CMULESTemplates.C}`
  - `finiteVolume/ddtSchemes/EulerDdtScheme/EulerDdtScheme.C`
  - `finiteVolume/laplacianSchemes/gaussLaplacianScheme/`
  - `finiteVolume/fvc/{fvcReconstruct.C,fvcAverage.C}`
  - `interpolation/surfaceInterpolation/{surfaceInterpolation,schemes/linearUpwind}/`
  - `cfdTools/general/{constrainHbyA,constrainPressure}/`
  - `fields/fvPatchFields/derived/{fixedFluxPressure,totalPressure,pressureInletOutletVelocity}/`
- **Two-phase models:** `/opt/openfoam13/src/twoPhaseModels/{interfaceCompression/interfaceCompression/interfaceCompression.C,interfaceProperties/interfaceProperties.C}`
- **Residual normalization:** `/opt/openfoam13/src/OpenFOAM/matrices/lduMatrix/lduMatrix/lduMatrixSolver.C`
- **Validation and UX assets:**
  - the `beamWeldFoam/tutorials/EB_3D_coarse` tutorial;
  - the `LasSim_1` case;
  - `extract_melted_zone.py` with `AreaZF.csv`;
  - the `runs/<timestamp>/run.json` format, which the run-manifest design follows.

## First actions after approval

1. **Create the isolated `~/gpuFV` folder (git)** with `etc/env.sh`, `platforms/` and `third_party/`, and record checksums of `~/OpenFOAM/gustavodominoni-13` as the "untouched" baseline.
2. **Phase 0 toolchain.** I propose the exact commands (Option A or B), you approve the sudo steps, and I verify with the CUDA and AmgX smoke tests plus the "beamWeldFoam still works unchanged" check.
3. **Copy LasSim_1 and EB_3D_coarse into `~/gpuFV/cases/`.** When you give the go-ahead (and with the rank count you choose), start the niced CPU baseline and tolerance-study runs in `~/gpuFV/reference/`.
4. **Build the skeleton:** CMake/wmake setup, device utilities, the session layer, `api/gpufv.h` and the `gpuFVRun` CLI. Build up to the Phase 1 acceptance gate: bitwise round trip on the LasSim_1 copy and passing API lifecycle tests.
