# Phase 7 plan: performance engineering (draft, 2026-10-08)

Status: a draft for review on 2026-10-09. Nothing here is implemented yet. The open questions at the end need the user's answers before work starts.

## 1. Where we start

**Case:** EB_3D_coarse, 364,500 cells, melting regime (t ≈ 0.058–0.059). RTX 2000 Ada Laptop: 8 GB, about 256 GB/s, FP64 at 1/64 of FP32, 30 W cap.

**Speed:**

| | s/step | Notes |
|---|---|---|
| GPU, today | **0.234** | 4838 steps for 1 ms; 6 ε iterations per step; p_rgh 3 × ~15 GMG iterations |
| User's CPU run, 6 ranks | 0.92 | the GPU is about 4× faster |
| Serial foamRun | ~5 | |

**Stage profile** (`GPUFV_STAGE_TIMING`, 15 steps; the timer synchronises, so small stages are inflated):

| Stage | ms/step | Share |
|---|---|---|
| p_rgh solves (3 × GMG) | 74 | 33% |
| p_rgh assembly (3 ×) | 20 | 9% |
| p_rgh: phi, U, p (3 ×) | 11 | 5% |
| α (3 sub-cycles × [MULESCorr predictor, 2 × (compression flux, MULES limiter, update), interface]) | 59 | 26% |
| Thermal (TEqnConst + 6 ε iterations) | 42 | 19% |
| Momentum assembly | 16.5 | 7% |
| Properties, heat source, mixture | 4 | 2% |

**Rough lower bound (bandwidth):**
- A cell field is 2.9 MB and a face field 8.6 MB.
- A full step touches roughly 2–4 GB, so about 10–20 ms at 200 GB/s.
- The measured 234 ms is therefore ~10–20× above the bandwidth bound. Most of the gap is likely launch and synchronisation overhead and unfused passes, not arithmetic.

## 2. Goals

- **End goal (user's decision, 2026-10-09): the full EB_3D_coarse tutorial overnight on this laptop.** It replaces the original plan's "full LasSim_1 in under 24 h" (LasSim_1 needs fixing first).
  - The tutorial runs from t = 0 to endTime 0.12 s (the beam leaves the domain): about 550k steps. The user's run took 261,805 steps to t = 0.059, and the melting regime takes ~4,800 steps per ms.
  - Wall time for the full tutorial:

    | | s/step | Full tutorial |
    |---|---|---|
    | User's 6-rank CPU run | 0.92 | ~140 h (~67 h measured for the first half) |
    | GPU, 2026-10-09 | 0.212–0.218 | ~33 h |
    | Milestone 1 | ≤ 0.08 | **≤ ~12 h** |
    | Milestone 2 | ≤ 0.05 | ≤ ~8 h |

  - Accepted when a full run from t = 0 finishes in the milestone's time and its fusion zone (fusionZone, `tools/meltpool.py`) matches the user's CPU run at the times both have (to 0.06), within one cell.
- **Milestone 1:** ≤ 0.08 s/step on EB_3D_coarse in the melting regime (about 3× from today; ~11× the user's 6-rank run).
- **Milestone 2:** ≤ 0.05 s/step (~18× the 6-rank run). This is the original plan's "15–25× over 8 ranks". An 8-rank EB_3D_coarse CPU number does not exist yet; measuring it needs the user's go-ahead.
- **Secondary targets:** fewer than ~300 kernel launches and fewer than ~15 host synchronisations per step; the main streaming kernels at ≥ 70% of peak DRAM bandwidth.
- **Never at the cost of correctness:** every change keeps the existing gates green (§5).

## 3. Work items, by expected gain

### P0. Measure properly (about 1 h, first)

- **Nsight Systems trace of ~20 melting steps:**
  - per-kernel time;
  - launches per step;
  - host syncs per step, with where they come from;
  - gaps on the GPU timeline (launch latency under WSL/WDDM).
  - Check first that nsys works under WSL2 here.
- **Replace the synchronising stage timer** with CUDA-event timing (no added syncs), so the profile stays valid while optimising.
- **Nsight Compute on the top ~10 kernels:** achieved bandwidth, occupancy, registers.
- **Output:** `docs/performance.md`, with a table per stage, and `benchmarks/results.csv` (s/step per case and commit) for regression tracking.

### P1. Pressure (105 ms → target ≤ 35 ms; about 3–4 h)

The matrix is the same in all 3 correctors of a step (rAUf is fixed per step).
1. **Check whether the GMG hierarchy is rebuilt per corrector.** "p_rgh assembly" at 6.5 ms per corrector is far too slow for a Laplacian. Build the hierarchy once per step.
2. **Offline solver tuning on the dumped EB_3D_coarse p_rgh systems** (reference dumps, steps 56–60, 3 solves each). No full runs are needed:
   - GMG cycle, smoother sweeps, coarsening and coarse solve;
   - AmgX (FCG + AMG) against GMG on the same systems;
   - an FP32 preconditioner / multigrid hierarchy with an FP64 outer Krylov solver (the original plan's "dDFI" idea). It keeps the 1e-12 normalised tolerance on the outer FP64 residual, so OpenFOAM's convergence criterion is unchanged.
   - Measure: iterations and ms to tolerance 1e-12.
3. **Residual-check interval:** check every N iterations instead of every iteration (configurable; the original plan's `residualCheckInterval`).
4. **Fuse** phiHbyA, phig and constrainPressure, and the phi/U/p updates.

### P2. α step (59 ms → target ≤ 25 ms; about 3 h)

- **Fuse** the high-order flux (vanLeer + interfaceCompression) into one face kernel. Fuse the MULES limiter's per-pass kernels: sums, λ update and residual.
- **MULES early exit:** it syncs once per limiter pass. Options:
  - (a) keep it (OpenFOAM semantics) but merge the check into the pass kernel;
  - (b) a CUDA graph with a conditional while node (CUDA ≥ 12.3), moving the loop onto the device.
- **CUDA graph** for one α sub-cycle (fixed kernel sequence, about 3 × replay per step).

### P3. Thermal step (42 ms → target ≤ 15 ms; about 2–3 h)

- **No full matrix copy per ε iteration:** keep TEqnConst, and apply the per-iteration diagonal and source changes plus relax in one fused kernel.
- **Fuse** TRHS (ddt + div) with beamThermoSources.
- **DILU-PBiCGStab:** it takes 1–2 iterations; the preconditioner set-up per iteration (the diagonal changes) dominates, so look at it.
- **ε update + residual:** already one kernel plus one reduction. Keep the one sync per iteration (the loop decision), or move it into a conditional graph node later.

### P4. Momentum assembly (16.5 ms → ≤ 8 ms; about 1 h)

- Fuse grad(U) → dev2(T()) → dotInterpolate and the divDevTau face terms.
- Fuse Sp(DC) and the Marangoni source into the same pass.

### P5. Launch and sync overhead (cross-cutting; about 2 h)

- **Remove per-step syncs that are not needed:**
  - beamHeatSource's deposit count readback (keep it for gpuFVBeamCheck only); **done 2026-10-09**;
  - per-solve log formatting that waits on the device; batch the residuals into one readback per stage.
- **CUDA Graphs** for the fixed sequences: momentum assembly, the pressure-corrector pre-solve part, the α sub-cycle.
- The step's unavoidable syncs: Δt (Courant), solver convergence checks, the ε-loop decision, MULES passes (unless graphed).

### P6 (later, separate gate). Selective FP32

pVap, Qv, beam intensity and property kernels in FP32 only after validation against FP64 on the 1 ms melt metrics. Not in milestone 1.

## 4. Order of work

1. P0 measure (with numbers, revise this plan).
2. P1 offline solver study on dumped systems.
3. P1 in the solver.
4. P5 cheap sync removals.
5. P2.
6. P3.
7. P4.
8. Graphs.

Re-measure after each item and append to `benchmarks/results.csv`.

## 5. Gates for every change

- `tests/run_all.sh` ALL PASSED, in particular:
  - the operator oracle bitwise in the oracle core (unchanged kernels must stay bitwise; a fused kernel keeps OpenFOAM's rounding order);
  - the PISO and damBreak gates;
  - the beam check (heating, melting, melting tight);
  - the tight restart step (U ≤ 1e-7, T ≤ 1e-8);
  - 60 steps from t = 0 (≤ 1e-8).
- The 1 ms melt run (`run_gpu_1ms.sh` + `compare_1ms.sh`) after each milestone: melt-pool metrics within one cell of the CPU, ε iterations per step unchanged in distribution. It needs a GPU go-ahead each time (about 10–20 min of GPU time).
- Solver changes (FP32 preconditioning, check intervals) change iteration paths but not the converged tolerance. They are judged by the tight-solver gates and the metrics, as the multicolour DILU already is.

## 6. Risks

- **nsys under WSL2** may not trace everything (WDDM). Fallback: CUDA-event timers and `cudaProfilerStart/Stop` regions.
- **The 30 W laptop GPU** throttles: log clocks and power during benchmarks (nvidia-smi showed 2175 MHz and 25 W during today's runs).
- **FP32 multigrid** may stall at 1e-12 normalised residuals; the outer FP64 Krylov solver must carry the last digits. Test on the dumped systems first.
- **FP32 V-cycle range (review, 2026-10-13).** `StructuredMg::applyDirect` rounds the FP64 residual straight to float, with no scaling. Fine at EB_3D_coarse's magnitudes, but a case with much smaller coefficients or residuals could underflow (float min normal ≈ 1.2e-38) and stall or break the FCG solve. Not seen so far. Way out: `GPUFV_GMG_FP32=0`. A fix would scale the residual by its max norm before the cast (changes the FP32 path's results, so it needs the §7a gates).
- **Graphs and conditional nodes need CUDA ≥ 12.3.** The toolkit here is 12.4; check the driver's support (552.74).

## 7a. User's answers (2026-10-08, end of day)

1. **Rounding policy:** accepted, as long as the simulation stays usable for real cases. Operationally:
   - every §5 gate holds;
   - the 1 ms melt run against the user's CPU run keeps the melt-pool size within one cell and peak T within ~1%;
   - ε-iteration counts per step keep the same distribution.
   - A change that fails the melt-metric check is reverted or put behind an option, whatever speed it gains.
2. **Speed reference:** an 8-rank EB_3D_coarse CPU baseline on 2026-10-09, if it takes about 30 minutes. Proposal: 200 niced steps from the user's 0.058 on 8 ranks (scripts/dump_systems.sh with ranks 8 has the decomposition logic). This is roughly 3–5 minutes at the user's 6-rank speed, plus decomposition, so well inside 30 minutes. Report the s/step.
3. **Order:** pressure first. One alternative worth considering: do P5's cheap sync removals (the heat-source count, batched log readbacks) in the first hour as well. They are small, low-risk and make the P0 trace cleaner.
4. **Mixed precision: proposal.** Treat it as an experiment inside P1's offline study, not a commitment:
   - Run the dumped p_rgh systems with an FP32 multigrid preconditioner inside the FP64 Krylov solver, against all-FP64.
   - Adopt it for milestone 1 only if it (a) reaches the same 1e-12 normalised residual on every dumped system, (b) saves ≥ 30% of the pressure-solve time, and (c) passes the 1 ms melt-metric check.
   - Otherwise defer it to after milestone 1.
   - FP32 in the physics kernels (P6) stays out of milestone 1.

**8-rank CPU baseline, measured 2026-10-08 (user-approved):**
- Run: `START_TIME=0.058 scripts/dump_systems.sh <user case> reference/EB_3D_coarse_p8_058 200 "" 8`, niced, on this laptop under WSL.
- 64 steps from 0.058 (to the next multiple of 200 in the time index) in 82 s.
- **1.24 s/step** (ExecutionTime; ClockTime 1.25). ε iterations: 6 in 63 steps, 7 in 1.
- Slower than the user's 6-rank 0.92 s/step: niced at 19, and the WSL core and memory limits on this laptop mean 8 ranks don't scale here.
- **The GPU's 0.234 s/step is about 5.3× this 8-rank number.**
- Milestones in these terms: 0.08 s/step is about 15×, and 0.05 s/step is about 25×. That is the original plan's "15–25× over 8 ranks".
- **The fair reference is 6 ranks.** The Core Ultra 9 185H has 6 performance cores, so ranks 7–8 run on efficiency cores and slow every rank (confirmed with the user). The user's 6-rank 0.92 s/step is the laptop's best CPU configuration: the GPU is 3.9× today, milestone 1 would be about 11.5× and milestone 2 about 18×.

**Quick checks, 2026-10-08 (end of day):**
- **nsys and ncu are NOT installed** (WSL; the CUDA 12.4 toolkit is there). P0 needs Nsight Systems/Compute first. Options:
  - NVIDIA's `.run` / `.deb` packages unpacked into `~/gpuFV/third_party` (no sudo, isolated);
  - apt `cuda-nsight-systems-12-4` / `cuda-nsight-compute-12-4` (sudo).
  - Ask the user. Fallback without them: CUDA-event stage timers (P0's second item).
- **The GMG (StructuredMg) rebuilds its levels at every solve by design**, one gather kernel per level ("no setup worth reusing"). So P1 item 1 changes:
  - the 6.5 ms "p_rgh assembly" per corrector is not hierarchy setup. It is H(U), HbyA, flux, ddtCorr, snGrad(ρ·rhok), phig, constrainPressure and the Laplacian build; break it down with event timers.
  - Reusing the levels across the 3 correctors is a small extra item (measure the level build first).

**Nsight Systems installed (2026-10-08):**
- The user installed `nsight-systems-2024.2.3` with apt from NVIDIA's ubuntu2404 repository (the oldest available, CUDA 12.5 era): `/usr/local/bin/nsys`.
- Test: `build/nsystest.sh`, 5 melting steps, report `build/nsys/test.nsys-rep`.
- CUDA **API** tracing works. GPU **kernel** activity is not captured ("does not contain CUDA kernel data"), likely WSL/driver 552.74. Kernel times will come from CUDA-event timers (P0).
- First API numbers (5 steps plus setup):
  - 33,140 `cudaLaunchKernel`, avg 9.3 µs: several thousand launches per step, ~50 ms/step of launch overhead;
  - 2,290 `cudaMemcpyAsync`, 1.07 s total = 57% of API time (small device-to-host readbacks that the host waits on);
  - 1,024 `cudaMemcpy`, 0.18 s;
  - 1,372 `cudaMalloc` (check none are inside the time loop).
- **Stefan 1-D trace (2026-10-09, `build/nsys_stefan.sh`, 200 steps on 200 cells, so the GPU work itself is negligible):** 31 ms/step under nsys (26.6 ms without). Per step:
  - 1,636 `cudaLaunchKernel` at 8.8 µs = 14.3 ms;
  - 321 `cudaMemcpyAsync` (blocking readbacks) at 26.6 µs = 8.5 ms;
  - 229 `cudaMemsetAsync` = 1.8 ms;
  - ~19 `cudaMalloc` + ~19 `cudaFree` **inside the time loop** (matrix copies/creations per ε iteration and per operator call; `cudaFree` also synchronises the device).
  - CUDA API calls take ~85% of the wall time. This is the per-step floor that does not shrink with the mesh; on EB_3D_coarse (~6,600 launches/step) the launch calls alone are ~60 ms of the 234 ms step, so milestone 1 (80 ms) needs P5.
- **Consequence for the plan:** launch and sync overhead (P5) is probably as large as the pressure solve. Proposal: P0 counts launches and readbacks per stage; then do P5 (fewer readbacks, fused kernels, graphs) alongside P1, not after.

## 8. P0 results (2026-10-09)

**Instrumentation** (no effect on results; run_beam_from0 unchanged):
- `GPUFV_STAGE_TIMING=N`: the engine records a CUDA event, the host time, the device allocation count and an NVTX mark at each stage mark (`Engine::stageMark`, no synchronisation) and prints a per-stage table every N steps (`Engine::stageReport`). It replaces the old synchronising timer.
- Finer marks: momentum (3 parts), thermal (TEqnConst + 4 parts per ε iteration + tail), p_rgh corrector (7 parts).
- `benchmarks/EB_3D_coarse/profile_melt.sh [steps] [every]`: a plain run for the table, then an nsys run; `tools/nsys_stages.py` charges every CUDA API call to its stage.

**Melting regime, steady state** (steps 11–30 from 0.059; 218 ms/step):

| Stage (per step) | GPU timeline ms | Launches | Readbacks + syncs | Notes |
|---|---|---|---|---|
| p_rgh solve (3 × GMG) | 70.5 | 3,722 | 139 | ~1,240 launches per solve, ~80 per V-cycle; host 88 ms > GPU: launch-bound |
| α (3 sub-cycles) | 57 | 573 | ~150 | MULESCorr predictor: 29 syncs, 39 memsets |
| thermal (6 ε iterations) | 41 | 497 | ~120 | TEqn copy: 102 memsets, 6 cudaMalloc + 6 cudaFree per step |
| p_rgh rest (3 correctors) | 28 | 300 | ~70 | |
| momentum | 15.5 | 67 | 4 | 3 cudaMalloc + 3 cudaFree per step |
| properties, mixture, end of step | 5 | 135 | ~40 | |
| **total** | **218** | **5,294** | **~500** | 12 allocations/step remain (0 expected) |

Reading the table:
- The GPU column is the time between the stage's events on the GPU timeline, idle gaps included. The host column (in the log) also includes waiting at a readback for work queued by earlier stages (for example "continuity errors" waits for "phi, U"), so it is not a per-stage cost.
- ~5,300 launches at ~9 µs is ~46 ms/step of host launch time. Where kernels are short (GMG coarse levels, small reductions), the GPU waits for the host.

**Done on 2026-10-09** (each bitwise identical to before: `benchmarks/EB_3D_coarse/ab_melt.sh` / `build/cmp_time_dirs.sh` compare every written file of a 35-step melting run; gates pass):

| Change | Effect (EB_3D_coarse melting) |
|---|---|
| GMG V-cycle as a CUDA graph (`GPUFV_GMG_GRAPH`, default on) | p_rgh solve launches 3,722 → 584 per step; solve 70.5 → 57 ms; step 0.235 → 0.221 s |
| Matrix pool: no conversion between scalar and vector matrices | 12 → 0 device allocations per step (and their `cudaFree` syncs); momentum 15.4 → 12.7 ms, ε-loop matrix copy 8.3 → 6.1 ms; step 0.218 s |
| Heat-source count readback removed (earlier today) | one sync less per step |

Steady-state profile now: 202.6 ms/step on the GPU timeline, 2,155 launches, 0 allocations.

**GMG settings re-tuned with the graph** (`benchmarks/EB_3D_coarse/gmg_settings.sh`; pre/post sweeps, coarse-correction scale; one run each):

| pre post scale | s/step | p_rgh iterations min/mean/max | p_rgh solve ms/step |
|---|---|---|---|
| **3 3 1.5 (default)** | **0.212** | 10/14.8/19 | **55.2** |
| 2 2 1.5 | 0.217 | 13/19.0/25 | 57.8 |
| 4 4 1.5 | 0.224 | 9/13.1/17 | 60.9 |
| 2 2 1.0 | 0.233 | 18/25.2/34 | 74.8 |
| 1 1 1.5 | 0.235 | 25/33.5/46 | 74.9 |
| 1 1 1.0 | 0.237 | 25/34.9/48 | 78.6 |

The default stays. One FCG iteration (V-cycle + Amul + reductions) costs ~1.2 ms, about what 12 Gauss–Seidel half-sweeps over 364k cells cost at ~200 GB/s: **the solve is now bandwidth-bound**. Further pressure gains need less memory traffic per cycle: an FP32 V-cycle inside the FP64 FCG (the gated mixed-precision experiment) or the structured 7-point storage of Phase 8 (the solvers read the matrix through the face-indexed gather, ~190 B/cell per product).

**Next (proposal):**
1. FP32 V-cycle experiment on the dumped p_rgh systems, then in the solver (gate: same 1e-12 normalised residual, ≥ 30% saving, 1 ms melt metrics).
2. α step (57 ms): fuse the compression flux and the MULES limiter passes; the MULESCorr predictor's 29 syncs per step (smoothSolver residual checks).
3. Thermal (41 ms): fuse TRHS with the pointwise sources; keep TEqnConst and apply the per-iteration diagonal/source changes in one kernel instead of a full matrix copy (102 memsets per step).

## 9. Road to milestone 2 (≤ 0.05 s/step): ideas and budget (2026-10-09, for review)

**Budget.** Today's 203 ms/step (GPU timeline) against a 50 ms target. Cell field 2.9 MB, face field 8.6 MB; at ~200 GB/s a full read of one costs 15 µs / 43 µs.

| Stage | Now ms | Target ms | Main levers |
|---|---|---|---|
| p_rgh solve (3 × ~15 FCG iterations) | 57 | 15–18 | FP32 V-cycle; fused red-black sweeps; device-side convergence loop |
| α (3 sub-cycles) | 57 | 12–15 | fused compression-flux and MULES kernels; graph per sub-cycle |
| thermal (6 ε iterations) | 41 | 10–12 | no matrix copy per iteration; fused TRHS + sources; structured T matrix |
| p_rgh rest (3 correctors) | 28 | 6–8 | fused HbyA/phiHbyA/phig/constrainPressure; assemble the Laplacian straight into the multigrid's 7-point storage |
| momentum | 13 | 4–5 | fused grad(U) → dev2 → dotInterpolate → div |
| properties, mixture, end of step | 7 | 3 | fusion |
| **total** | **203** | **50–61** | plus: ~500 syncs/step cost ~15–25 ms of GPU idle today |

Reading: milestone 2 needs nearly every lever; the sum of the targets lands at 50–60 ms, so it is at the edge on this laptop. Milestone 1 (80 ms) has margin.

**Ideas, by type** (S = bitwise-safe, P = changes the solver's iteration path only, A = changes the algorithm, needs the user's opt-in):

1. **Fusion (S).** OpenFOAM evaluates one operation per pass with a temporary each; fused kernels that keep each operation's rounding (no FMA, same order) give the same bits with a fraction of the traffic. Literature: 1.2–1.35× for whole memory-bound apps from fusion alone (Wahib & Maruyama, SC14), 3–4× when the design is built around it (Trojak et al. 2021). Brae (a CUDA OpenFOAM-compatible solver) credits keeping the whole loop on the device plus fusion for 5–30× over AmgX/PETSc offloads.
2. **Sync removal (S/P).** Readbacks into pinned host memory (S; today's `fetch` and `deviceMax` copy into pageable memory). Device-side solver loops with CUDA conditional WHILE graph nodes (CUDA ≥ 12.3; the convergence test runs on the device, the host reads the residuals once per stage for the log) (S). Alternative: unrolled batches of k iterations per graph, check between batches (P: up to k−1 extra iterations; ~1.4× in arXiv 2501.09398, "kernel batching with CUDA graphs").
3. **Mixed precision in the pressure multigrid (P, gated).** FP32 levels and smoother inside the FP64 FCG: the V-cycle's traffic halves; reported gains 1.6–2.5× on the multigrid part (Glimberg et al.; Oo & Vogel 2020, FP16) and 16% on a whole ocean-model Poisson solver (Yamagishi & Matsumura). The FP64 outer loop keeps the 1e-12 criterion.
4. **Smoother kernels (S or P).** Red and black half-sweeps in one kernel on shared-memory tiles (8×8×8 tiles, one block each, as in the 2026 octree multigrid preprint); residual + restriction fused. Same arithmetic per cell (S) if the update order within a colour is kept.
5. **Structured storage for every matrix (S).** The multigrid already keeps its levels by direction; the T and U matrices and the p_rgh assembly still go through the face-indexed gather (~190 B/cell per product). This pulls part of Phase 8 forward.
6. **Overlap (S).** Independent stages on a second stream (e.g. viscous dissipation and TEqnConst need U^n only and can run beside the momentum assembly); helps small, latency-bound kernels.
7. **ε loop (A).** 6 iterations per step take ~35 ms. Better liquid-fraction updates reach the same tolerance in fewer iterations (an "optimum enthalpy" scheme needs 1/7–1/9 of the source-based method's iterations, Energies 2019/2021). This changes beamWeldFoam's algorithm, so it would be an opt-in physics option with its own validation (Stefan gate, 1 ms melt metrics).
8. Out of scope: Δt (maxCo 0.2, maxAlphaCo 0.1, nAlphaSubCycles 3) is the user's case setting; it is the largest lever but not ours.

**Results and new leads (2026-10-09, late morning):**
- Pinned + batched readbacks (S): syncs 128 → 92 per step, no measurable time change.
- FP32 V-cycle (P, `GPUFV_GMG_FP32=1`): p_rgh solve 57 → 39 ms/step with identical iteration counts; every solve reaches 1e-12. **1 ms melt check passed:** molten cells 5812 vs the CPU's 5809 (FP64 GPU 5810), depth equal, width/length within one cell, peak T 3742.7 vs 3726.7 K (+0.4%; FP64 GPU +0.8%), ε iterations 97.7% at 6 as before; 0.187 s/step over the 1 ms. All three gates of §7a met: proposal to make it the default.
- α: MULES runs close to the bandwidth of its data layout (one cell gather + one face pass per limiter iteration ≈ 2.7 ms per call), so fusion alone gains little there; the data layout is the lever.
- Structured addressing (S): the engine's structured backend (Phase 2, oracle-tested) computes the cell→face addressing; `forEachCellFaceNb` also hands the gathers their side (owner or not) and neighbour, so the structured path reads no owner/neighbour/face lists. `GPUFV_MESH_BACKEND=structured` selects it (single-block meshes). **Measured: 0.223 → 0.193 s/step (−13.5%), bitwise identical** (35-step melt A/B, run_oracle both backends bitwise). With the FP32 V-cycle: **0.176 s/step**. Gates (beam_step TIGHT, from0, piso, dambreak, stefan) pass with the defaults and with FP32 + structured.
- **v8 (c892dd0):** `MeshBackend::automatic` as the session default (structured when the mesh passes the face-by-face single-block check); face kernels run one thread per cell over its +x/+y/+z faces on the structured backend (`parallelForInternalFaces`); one readback less per iterating T solve; **the FP32 V-cycle as the default** (§7a rule: (a) the 14 dumped melting systems reach the same residual with the same iterations, (b) −32% p_rgh solve, (c) the 1 ms melt check); `GPUFV_KERNEL_TIMING=1`, per-kernel GPU times in the stage report (CUDA events around every parallelFor launch; nsys has no kernel trace under WSL). 0.182 s/step.
- **Kernel profile (v8, per step):** most top kernels are FP64-arithmetic bound (divisions, sqrt, exp at 1/64 rate), not bandwidth bound: gaussGrad (scalar) 9.4 ms (25 calls), MULES lambda gather 8.2, thermo sources 6.4, interface normal 6.0, reconstruct 5.7 (3 calls, 1.9 ms each: Sf/magSf divided per face per call), vanLeer weights 4.9, FCG vector updates 5.1.
- **v9 (exact arithmetic shortcuts and fusion, all bitwise identical):** interfaceCompression in one face pass with phi·alpha_f and the correction flux (was 8 passes); the interface-normal kernel interpolates the gradient itself; the vanLeer limiter reuses calculateK's grad(alpha) (alpha unchanged in between); divisions skipped where their result is known exactly (vanLeer limiter +0 for r ≤ 0; compression term and nHatf with zero numerators; MULES lambdas when num ≥ den or num ≤ 0); thermo sources and pVap skip exp/sqrt/divisions below the evaporation ramp (Qv is then exactly +0; guarded by host checks that make QvFull finite). **0.163 s/step.**
- **v10 (in test):** single-pass MULES limiter iterations (face lambdas rebuilt from the previous iteration's cell values; no face array, no face pass; tolerance-free runs only); SfHat cached for reconstruct; zero-numerator divisions skipped in gaussGrad, surfaceIntegrate and the MULES correction; calculateK's K only where it is read (last sub-cycle), and the final calculateK of a sub-cycle only in the last sub-cycle.
- Research leads (2026-10-09): (1) L2 persistence (`cudaAccessPolicyWindow`) for the FP32 finest-level matrix (~9 MB), re-read by every sweep: S, small effort, evidence thin; (2) BiCGStab with the vector updates merged into the reductions (Rupp et al., arXiv 1410.4054; ~30% to 3× for small/medium systems), keeping the arithmetic (S); (3) multicolour orderings: no recent controlled GPU evidence; low priority.

**Proposed order:** pinned readbacks (S, small) → pressure (FP32 V-cycle experiment, fused smoother) → α fusion → thermal (no copy, fusion) → device-side solver loops → p_rgh rest and momentum fusion → structured T/U storage. Re-profile after each; milestone 1 should fall out on the way.

Sources: SPUMA (arXiv 2512.22215); Oo & Vogel, arXiv 2007.07539; mixed-precision survey arXiv 2007.06674; Wahib & Maruyama SC14; arXiv 2501.09398 (graph batching); NVIDIA, "Dynamic control flow in CUDA graphs with conditional nodes"; matrix-free octree multigrid arXiv 2604.18886; Energies 12(5):868 and 14(2):354 (enthalpy methods); brae (github.com/simd-ai/brae).

**Revised order (P1 and P5 merge), as planned before the measurements above:**
1. **GMG solve: CUDA graph of the V-cycle** (one launch per cycle instead of ~80) and fewer residual readbacks. Target: p_rgh solve 70 → ~25 ms/step.
2. **Allocations in the loop:** the matrix copy of the ε loop and the vector momentum matrices allocate and free each step (`cudaFree` synchronises the device).
3. **MULESCorr predictor and the T solve:** syncs per sweep/iteration (smoothSolver residual checks, DILU set-up).
4. Then P2/P3 fusion, measured with the same table.

## 7. Questions for the user (review on 2026-10-09)

1. **Rounding policy for the release build.** Today it mostly reproduces OpenFOAM's rounding, so results match to round-off. Fusing and reordering kernels, and FP32 preconditioning, will move results by round-off amounts and solver paths (as multicolour DILU already does). Is that acceptable if all the gates above hold? (The oracle build stays bitwise for the operators.)
2. **Speed reference.** Use the user's 6-rank 0.92 s/step, or measure an 8-rank EB_3D_coarse CPU baseline (needs a CPU run; about 15–30 min niced for a few hundred steps)?
3. **Order.** Pressure first (largest share, offline tuning possible), as proposed?
4. **Mixed precision (FP32 multigrid inside an FP64 Krylov solver).** In scope for milestone 1, or later?

## 10. Plan for the next work day (written 2026-10-09 after v11, 0e52904)

**Start point (v11 run, 35 melting steps):**
- 0.155 s/step plain; 150 ms on the GPU timeline.
- The per-kernel table times 106 ms. The V-cycle graph's kernels are not in it; the rest is idle gaps and memsets/copies.
- That run's GPU was ~14% slower than the v10 run on unchanged kernels, so compare per stage, not only s/step.

**Gains below are estimates.** Measure before and after each item with `build/vN_s6.sh` (stage table and kernel table).

| # | Item | Type | Est. gain ms/step | Effort | Why |
|---|---|---|---|---|---|
| 0 | **Measure the idle gaps per stage**: `profile_melt` nsys pass with `tools/nsys_stages.py`, syncs and readbacks per stage at v11 | – | 0 (decides 1 vs 2) | 15 min | The GPU timeline is 150 ms but the kernels add up to ~106 + ~25 (V-cycle); ~20 ms is idle. This shows where. |
| 1 | **Solver loops without a sync per iteration:** MULESCorr predictor smoothSolver (GPU 10.8, host 30.4 ms), T PBiCGStab in the ε loop (GPU 7.4, host 34.8 ms), FCG checks. Batches of k iterations guarded by a device flag: once converged, the remaining iterations in the batch do nothing, so results are bitwise identical to checking every iteration. The host reads the flag once per batch. | S | 8–15 | 2–3 h | The GPU waits for the host at every residual check. |
| 2 | **Fuse the session's element-wise chains:** `elementwise#6/#4/#2` + `addArrays#2`, ~420 launches and ~13 ms per step. Fused kernels keep each operation's rounding (no FMA contraction, same order). | S | 6–9 | 2 h | Many full-field passes, each re-reading its inputs. |
| 3 | **p_rgh outside the solve** (~25 ms over 3 correctors): fuse phiHbyA + ddtCorr, phig + constrainPressure, phi/U/p updates; assemble the Laplacian straight into the GMG's 7-point storage (pEqn 6.1 ms). | S | 8–12 | 3 h | Several face passes per corrector over the same data. |
| 4 | **Thermal ε loop:** keep TEqnConst and apply the per-iteration diagonal/source changes and relax in one kernel instead of a full matrix copy (6.97 ms); fuse TRHS with the thermo sources (6.39 ms). | S | 6–8 | 2 h | The matrix copy is 6 full matrix writes per step. |
| 5 | **Momentum:** fuse grad(U) → dev2 → dotInterpolate → divDevTau (6.99 ms) and Sp(DC) + Marangoni. | S | 3–4 | 1–2 h | |
| 6 | **CUDA graphs** for the α sub-cycle and momentum, once 1 has removed their syncs. | S | 3–8 (uncertain) | 2 h | ~2,000 launches per step at ~9 µs of host time each. |

**Expected result:** the bitwise-safe items 1–6 would bring the step from ~150 ms to roughly 100–115 ms (0.10–0.115 s/step). That is real progress, but probably **not milestone 1 (80 ms)** on its own.

**Decision for the user (the lever beyond that):**
- The top kernels are FP64-arithmetic bound (divisions, sqrt and exp at 1/64 of the FP32 rate). They are interfaceNormal (913 µs/call), interfaceCompressionFlux (1041 µs/call), gaussGrad, the MULES lambdas and the thermo sources, about 35 ms per step together.
- Running only their arithmetic in FP32 (inputs and outputs stay FP64) is type A. It would be judged by the same §7a rule as the FP32 V-cycle: same residuals, a saving of at least 30%, and the 1 ms melt check passed.
- The alternative is structured 7-point storage for the T/U matrices (Phase 8 brought forward; S, larger effort).

**Order:** 0 → 1 → 2 → 3 → 4 → 5 → 6. After item 3, re-profile, then ask the user about FP32 arithmetic before continuing. Each batch goes to gpufv-runner (`mk_vN.sh` → `vN_s{1,2,3,6,4,7}.sh`); commit locally only after it passes; run the 1 ms melt check when 0.08 s/step is in reach.

## 11. Results of 2026-10-13 (v12–v17)

Every batch was bitwise identical to `ab_ref_7bb49ec` (FP64 path) and between the mesh backends; oracle 14/14 and all 5 gates passed. GPU ms are per step from the `vN_s6` stage table; s/step from single runs varies ±10% with the GPU's clocks.

| Commit | Change | Measured |
|---|---|---|
| 34d9120 (v12) | Session review fixes: malformed commands rejected, no second loop while paused, step lock for queries/get_field, forced-write diagnostics, MELTING keys required, warning events | – |
| – (v13, shelved: `build/v13_item1a.patch`) | §10 item 1 for the α predictor: convergence checked on the device, host read every 4 iterations | bitwise, **no gain** (0.151 vs 0.154 s/step): the GPU is busy the whole step, so the per-iteration syncs cost little. Item 1 for T dropped. |
| 384c5ab (v14) | Pressure-corrector terms with step-constant operands (rhorAUf·ddtCorr, phig, gh term) once per step; thermal mu = correctMixture's nu.num | phiHbyA+phig 8.5 → 4.2 ms, TEqnConst −0.5 ms |
| b269a6e (v15) | ε loop: `beamTemperatureMatrix` sets the diagonal, source and boundary coefficients from TEqnConst in one kernel (no per-iteration copy, no temporary Su/Sp matrices) | TEqn stage 7.25 → 2.14 ms |
| 4515b01 (v16) | Field ops and mag: internal + boundary values in one launch | ~1 ms, within noise |
| 9f1d0e5 (v17) | `FvmCall::grad`: div/laplacian take the caller's Gauss gradient; grad(U) once per step (was 4), gradAlpha1 from the interface's gradient | divDevTau 6.99 → 4.76, TEqnConst 4.8 → 3.75, beam properties 3.58 → 2.56 ms |

**Now:** GPU total ~137 ms/step (v11: 150); plain run 0.143 s/step.

**Checked and dropped:**
- p_rgh matrix reuse across correctors: about half the assembly is the non-orthogonal correction, which OpenFOAM 13 always computes (`correctedSnGrad::corrected()` is true) and which depends on the current p_rgh. Only ~1 ms left to gain.
- GMG hierarchy reuse: the update is one gather per level (coarsest ≤ 64 cells), ~0.5 ms per step.

**Remaining bitwise-safe items (small, ~3–5 ms together):** α predictor matrix once per step (~0.5 ms); in-place updates instead of `X.new` + assign (~1 ms); log-only readbacks once per step (<1 ms now; needed before CUDA graphs of the α sub-cycle); grad(T) for the TEqnConst div from the previous step's gradT (needs a guarantee that T and its boundary values did not change, e.g. a field version counter).

**Where the time is:** p_rgh solve ~34 ms (FCG + FP32 V-cycle, already tuned); FP64-arithmetic-bound kernels ~35 ms (mulesCorrect 9.7, interfaceNormal 6.5, interfaceCompressionFlux 6.3, gaussGrad<1> 5.9, beamThermoSources 2.9); T solve 7.3 ms.

**Decision for the user (unchanged, now more pressing):** milestone 1 (0.08 s/step) needs either FP32 arithmetic in the FP64-bound kernels (type A, §7a rule; start with interfaceNormal/compression flux/α gradient) or a datacenter GPU. A bitwise long shot: interfaceNormal divides three components by one denominator; one reciprocal plus an FMA correction per component can reproduce correctly rounded division, but that needs a careful proof and edge-case tests before use.

## 12. FP32 arithmetic trial (v18, 2026-10-13, 36feb74)

The user chose the FP32 route. `GPUFV_FP32_KERNELS` (bits, default 0 = the unchanged FP64 path) runs part of a kernel's arithmetic in FP32; inputs and outputs stay FP64 (type A):

| Bit | Kernel | In FP32 |
|---|---|---|
| 1 | interfaceNormal | 1/(\|gradAlphaf\| + deltaN): no FP64 sqrt or division |
| 2 | interfaceCompressionFlux | the vanLeer limiter (r, limiter, weight) and the compression term |
| 4 | mulesCorrect, limiter iterations | float copies of phiCorr and the cell bounds/sums; float lambdas (runs without a tolerance) |

The α gradient was dropped from the list: gaussGrad moves ~280 B/cell and runs near the bandwidth limit, so FP32 arithmetic does not help it (nor beamThermoSources, ~120 B/cell).

**Default path:** bitwise vs `ab_ref_7bb49ec`, backends bitwise, oracle 14/14, all 5 gates pass.

**With 7 (all three):**
- Kernels: interfaceNormal 6.4 → 1.9, compression flux 6.2 → 2.8, MULES limiter 9.5 → 1.4 ms/step (22.0 → 6.1, −72%). Plain runs 0.143/0.144 → 0.129/0.135 s/step (about −8%).
- 40 steps from 0.059: identical solver iterations, every solve at 1e-12; fields within ~1e-7 of FP64 (U 1e-6); α min −3e-14 (FP64 −6e-24), max unchanged; FP32 runs repeat bitwise.
- 1 ms melt check: molten cells 5833 vs CPU 5809 (FP64 GPU 5810, FP32 V-cycle default 5812); depth and length equal, width +1 cell; peak T 3764.0 K vs 3726.7 (+1.0%; FP64 GPU +0.8%, default +0.4%); ε at 6 iterations 97.2% of steps (97.7% before); α min over the 1 ms −1.0e-10.
- §7a: residuals and the ≥ 30% saving pass; the melt check is borderline (extents within one cell, but the molten-cell count drifts ~8× more than earlier variants and peak T sits on the 1% line), so the mode is not the default.

**Bisect (1 ms melt check per subset, same restart from 0.058):**

| Run | Molten cells | Peak T | Width / depth / length | ε at 6 iterations | α min |
|---|---|---|---|---|---|
| CPU (user's 6 ranks) | 5809 | 3726.7 K | 1.000 / 1.800 / 2.967 mm | – | – |
| FP64 GPU (2026-10-09) | 5810 | +0.8% | within one cell | 97.7% | – |
| Default, FP32 V-cycle (2026-10-09) | 5812 | +0.4% | within one cell | 97.7% | – |
| bits 3 (interface) | 5810 | +0.87% | +1 cell / equal / equal | 97.7% | −2.2e-21 |
| bits 4 (MULES limiter) | 5824 | +0.33% | +1 cell / +1 cell / equal | 96.7% | −6.4e-11 |
| bits 7 (all) | 5833 | +1.0% | +1 cell / equal / equal | 97.2% | −1.0e-10 |

- Peak T (one cell near the beam) moves by ±0.5% between variants that differ only in rounding, in no order of "more FP32" (bits 4 is the closest to the CPU), so it is noise at that level.
- The molten-cell drift and the α undershoot (−1e-11 to −1e-10) come with the MULES bit; bits 3 matches the FP64 GPU's count (5810), its ε distribution and FP64-level α bounds.
- **bits 3 passes §7a** (same residuals, interface kernels 12.6 → 4.7 ms/step = −63%, melt check within one cell, peak T inside 1%). Proposal: make 3 the default (as `GPUFV_GMG_FP32` was), after the standard batch with the s2 reference run at `GPUFV_FP32_KERNELS=0`. Saving about 8 ms/step.
- **MULES limiter (bit 4):** stays opt-in. A safer variant: limiter sums in FP64 (or float lambdas rounded down, so the limited fluxes never exceed the bounds), keeping the float lambda storage that carries most of the 8 ms gain.

**v19 (2026-10-13):** default 3 (`EngineOptions::fp32Kernels`, -1 = env or default; the oracle forces 0; the VoF gate scripts default to 0). MULES FP32 lambdas reduced by 2^-18 towards the bounds. FP64 path bitwise, backends bitwise with the default, gates pass on the FP64 path and also with 3 (beam_step U 1.8e-7, dambreak U 1.3e-7), oracle 14/14.

| 1 ms melt check | Molten cells | Peak T | Width / depth / length | ε at 6 | α min |
|---|---|---|---|---|---|
| bits 4, new MULES | 5816 | +0.09% | +1 cell / equal / equal | 98.0% | −2e-26 |
| bits 7, new MULES | 5822 | −0.34% | +1 cell / equal / +1 cell | 98.0% | −2e-26 |

The undershoot is gone (−6e-11 → −2e-26) and the molten-cell drift halved. 40 steps with 7: same iterations, fields within ~1e-5 of FP64 (the margin's small bias; 3 alone: ~1e-7). MULES limiter kernel 8.7 → 1.35 ms/step. 7 meets §7a; making it the default is the user's call.
