# Phase 8 plan: structured fast path (draft, 2026-10-13)

## Re-plan (2026-10-13, after steps 0–1)

**Decision: the structured fast path is suspended.** Its premise was DRAM traffic on a large, exactly rectilinear block. The reference case is EB_3D_coarse, the user's goal, and it matches neither half of that premise:

- At 364k cells the multigrid levels stay in L2, so the fused sweep (step 1) lost.
- The geometry is not exact, so steps 2 and 3 can't be bitwise.

LasSim_1 would fit the premise better, but it is not the reference (the user: not well configured).

**Instead:** a milestone push on EB_3D_coarse. Each item is measured stage by stage. Type A changes need the user's opt-in and the §7a rule.

Budget (default run, graph on, steady 10-step table, `build/p8_s2_unfb.out`): 111.4 ms GPU/step, before the `=7` default.

| Stage | ms/step |
|---|---|
| p_rgh solve | 31.7 (43.6 V-cycles) |
| alpha | 31.7, of which MULES 12.0 and MULESCorr predictor 9.1 |
| thermal | 20.3 (6 ε-iterations) |
| p_rgh rest | 16.4 |
| momentum | 7.7 |
| other | 3.7 |

`=7` (default since 2026-10-13) takes MULES to ~5, so the step is ≈ 104 ms. Milestone 1 needs ≈ 80 ms, i.e. about −24 ms more.

| # | Item | Type | Estimate (ms/step) | When |
|---|---|---|---|---|
| 1 | p_rgh solver controls: relTol on the first two correctors (p_rghFinal keeps 0), then the tolerance; V-cycles per corrector and the 1 ms melt check | A | −10 to −15 | 2026-10-14 (user) |
| 2 | Overnight validation t = 0 → 0.06 with the accumulated defaults against the user's 6-rank CPU run: the real acceptance of every type A change | – | – | after 1, user's go |
| 3 | Thermal ε-loop: fuse TRHS/sources, TEqn terms/relax and the ε update per iteration (same cell fields read 3×) | S | −3 to −5 | next |
| 4 | FP32 audit of the remaining kernels: achieved bytes/ms per kernel from the kernel table, to find any FP64-arithmetic-bound kernels left (reconstruct, H, divDevTau, dotInterpolate are candidates) | A | −3 to −8 (unknown until measured) | next |
| 5 | p_rgh rest: fuse pEqn assembly and phi/U reconstruction kernels | S | −3 to −5 | after 3 |
| 6 | Alpha: MULESCorr predictor and T solver tolerances (1e-12, relTol 0, like p_rgh) | A | −2 to −5 | with 1 |

Estimates are not measurements. If the sum falls short, the remaining lever is hardware: a datacenter GPU (full-rate FP64, 2–3 TB/s) runs the same code several times faster. The question of access is still open with the user.

### 2026-10-14: the true s/step

- gpuFVRun printed the moving average of the last steps (0.9·old + 0.1·step), which carries the final write. The 1 ms check's "0.151 s/step" is really 505.1 s / 4521 steps = **0.112 s/step**. kt_profile's "0.127" is 4.205 s / 35 = 0.120, warm-up included. gpuFVRun now prints both, with the run average last, which is what the scripts read.
- The user's CPU run takes ≈ 4 300 steps per ms throughout (time indices of its writes), so 0 → 0.12 is ≈ 525k steps. The fair metric for the overnight goal is **wall time per simulated ms**: the 1 ms check gives 506 s/ms, i.e. ≈ 17 h for 0.12 s if the whole run behaves like the melting regime. Milestone 1 (12 h) needs ≤ 360 s/ms.
- The wall time (112 ms/step) is close to the GPU stage total (≈ 104 ms with `=7`), so the GPU idles ≈ 8 ms/step. The stage table's per-stage "host ms" includes the timing's own synchronisation; it is not a measure of idle time.

### Item 1 results (2026-10-14, `build/i1_tol.log`, runs kept as `build/i1_<variant>`)

1 ms melt check (t = 0.058 → 0.059 from the user's run) per fvSolution variant; only the copied case's fvSolution changes (edited with sed: `foamDictionary -set` rewrites the file at 6 digits and rounds `HS_velocity`).

| Variant | Steps | Stepping s (per ms) | vs base | p_rgh it/step (corr. 1/2/3) | Molten cells (CPU 5809) | Peak T (CPU 3726.7 K) | α max − 1 |
|---|---|---|---|---|---|---|---|
| base (1e-12, relTol 0) | 4521 | 505.9 | – | 45.1 (17.6/15.3/12.2) | 5822 | 3713.9 (−0.34%) | 0 |
| r01: p_rgh relTol 0.01 | 4569 | 426.3 | −15.7% | 19.2 (2.0/3.1/14.1) | 5795 | 3781.5 (+1.47%) | 0 |
| r05: p_rgh relTol 0.05 | 4705 | 422.1 | −16.6% | 18.4 (1.0/2.2/15.2) | 5805 | 3770.6 (+1.18%) | 0 |
| r05t9: r05 + p_rgh tolerance 1e-9 | 4630 | 392.1 | **−22.5%** | 11.6 (1.0/2.2/8.5) | 5829 | 3747.2 (+0.55%) | 3e-9 |
| r05t9at: r05t9 + α, T tolerance 1e-9 | 5203 | 420.1 | −17.0% | 11.9 (1.0/2.2/8.7) | 5825 | 3737.1 (+0.28%) | 1e-9 |

- base reproduces v19's `=7` check exactly (4521 steps, the same metrics).
- Width, depth and length agree with the CPU within one cell in every variant.
- Noise reference: v19's `=4` and `=7` checks, which differ only by FP32 rounding, gave peak T 3730.1 and 3713.9 K (0.44% apart). Peak T is a single-cell maximum in a chaotic melt pool; one 1 ms sample per variant can't separate a bias from that noise.
- Loose solves raise the step count (smaller Courant-limited Δt), so s/step overstates the gain; the per-ms column is the real one.
- Item 6 (α and T tolerances) is rejected: it halves the T and α iterations but costs 12% more steps, net slower than r05t9.
- The choice between base, r05 and r05t9 is the user's (type A).

**3 ms window** (2026-10-14, `build/i4_window.log`, runs `build/i4_<variant>`): base and r05t9 back to back from the user's 0.056, compared with the CPU at 0.057, 0.058 and 0.059.

| t | Molten cells CPU / base / r05t9 | Peak T vs CPU: base / r05t9 |
|---|---|---|
| 0.057 | 5770 / 5788 / 5775 | −1.04% / −0.17% |
| 0.058 | 5797 / 5787 / 5789 | −1.19% / −0.33% |
| 0.059 | 5809 / 5825 / 5809 | +0.02% / +0.55% |

- Width, depth and length are within one cell of the CPU for both at every time; the deviation does not grow over the 3 ms.
- Stepping: base 1654.7 s (551.6 s/ms, 15 419 steps), r05t9 1333.6 s (444.5 s/ms, 15 827 steps): **−19.4%** per simulated ms. This window is costlier than 0.058 → 0.059 (more p_rgh iterations in base).
- Phase-1 volume over the 3 ms: base −1.18e-4, r05t9 −0.84e-4 (relative); outflow/evaporation, no conservation problem.
- α > 1: r05t9 reaches 1 + 4.8e-8 (in 72% of the alpha sub-steps some α exceeds 1); base never. The p_rgh tolerance 1e-9 leaves a continuity error of that order. r05 (tolerance 1e-12 kept) avoided it over 1 ms.

### Item 3 results (2026-10-14, type S: every step bitwise identical to the run before)

The ε loop runs ≈ 6 iterations per step; each T solve does about one PBiCGStab iteration (`build/t_iters.sh`). Three fusions and one exact shortcut:

| Change | Where | Switch |
|---|---|---|
| TEqn.relax() in beamTemperatureMatrix's pass; the off-diagonal magnitude sum once per step | EngineBeam.cu, session | `GPUFV_THERMAL_FUSED` bit 1 |
| ε update: both residual maxima reduced in its kernel (block reduce + atomicMax on the bits of values ≥ +0), delta written directly | EngineBeam.cu | bit 2 |
| TRHS = L·(ddt(ρ,ε) + div(ρφ,ε)) in one cell pass (`beamLatentRhs`; Gauss linear only, else the separate calls) | EngineBeam.cu, session | bit 4 |
| beamThermoSources: cold cells skip r's division; cells without phase change skip lc's two divisions (signed zero of (pc·L)·ρ) | EngineBeam.cu | none (exact, like the cold-cell skip) |

`GPUFV_THERMAL_FUSED` defaults to 7; 0 runs the separate kernels. Stage table (last 10 of 40 steps, default otherwise), before → after:

| Stage (ms/step) | Before (`tf_0`) | After (`tf3`) |
|---|---|---|
| TRHS, sources | 6.48 | 3.76 |
| TEqn terms, relax | 2.13 | 1.72 |
| T solve | 7.42 | 7.56 |
| ε update | 2.90 | 2.56 |
| ε loop | 18.93 | 15.60 (−3.3) |

beamThermoSources alone: 3.04 → 1.24 ms/step. A single 10-step table's total varies by ±2 ms (the p_rgh solve mostly), so the gain is read per stage. Left in the loop: the T solve, ≈ 1.25 ms per one-iteration solve (start residual, DILU setup, syncs).

### Item 5 and the 2026-10-18 proposals P2, P3, P4, P5, P7 (2026-10-19, type S)

From the cloud session's `propostas/2026-10-18-propostas-velocidade-solver.md` (branch `ccr-f309f768-h5ylud`), the user approved P2, P3, P4, P5 and P7. All are type S: every written field is bitwise identical (`ab_melt.sh 40`, each bit alone and all together, and the off path against the 2026-10-16 binaries). One switch, `GPUFV_SPEEDUP` (`core/include/gpufv/Speedup.hpp`), default 31, 0 = the earlier path:

| Bit | Proposal | Change |
|---|---|---|
| 1 | P2 alpha | No dead `alphaPhi2`/`alpha2` updates inside the sub-cycles, no `alpha10` copy for the first corrector; the predictor's flux written straight into `alphaPhi1`; flux updates, the ½-relaxation and `talphaPhi1` in place; `alpha2`, `alphaPhi2` and `rhoPhi` once, at the end (`alphaPredictorEnd`) |
| 2 | P3 pressure | HbyA with constrainHbyA, phiHbyA (no reference), phi + (phig+flux)/rAUf, and U with its assignable patches each in one pass; `assignValues` in one copy/kernel; `p` and its gh term only when read (writes, get_field: `solverModule::updateDeferredFields`), unless p_rgh needs a reference |
| 4 | P4 solvers | PBiCGStab's β, α, ω, PCG's β, α and the singularity test, and normFactor's average: one division by a one-thread kernel per iteration instead of one per cell |
| 8 | P5 beam | `beamEpsilonUpdate`: zero increments and clamped equilibrium fractions without division; `beamMomentumSources`: DC of a zero mask as a host constant, zero gradAlpha without sqrt/division, r ≤ 0 without division |
| 16 | P7 properties | `updateProperties` (37 FieldOps), `correctMixture` (12) and the running maxima in one pass each; `ddte1` only when read |

The fusions use one new engine call, `Engine::fieldProgram` (`EngineProgram.cu`): a chain of elementwise FieldOps in one kernel, each value with the operation and rounding of the separate call (`__dadd_rn`/`__dmul_rn`/`__ddiv_rn`, so nothing is contracted across steps), stores into existing fields in place, optional patch masks.

Measured (EB_3D_coarse melt restart, 200 steps, off/on alternated twice): 0.1027/0.1042 → 0.0981/0.0987 s/step, **−4.9%** (≈ −5 ms/step). Stage table (steady 10-step blocks), before → after: alpha update/interface 4.72 → 3.45, mixture/rhoPhi 0.51 → 0.14, properties/heat source 1.81 → 1.27, ε update 2.17 → 1.39–1.49, T solve 6.67 → 6.11–6.19, phi/U 3.48 → 2.97, p 0.33 → 0.02. H/HbyA and phiHbyA did not change measurably (the H gather and the flux dominate them). On a copy of the user's LasSim_1(test) run (1.044M cells, its own fvSolution, from t = 0.06, 47 steps, twice): 0.3384/0.3325 → 0.3056/0.3106 s/step, **≈ −8%**, the 30 written fields identical. `tests/run_all.sh` with the default (31): ALL PASSED. The proposal estimated 8–14 ms for these items; the rest of its estimate was in fusions not done here: P2c (the alphaPhi1 update inside MULES' last face pass), the laplacian's negation and the div source in pEqn (P8, 3f).

Goal: on single-block structured meshes (EB_3D_coarse, LasSim_1), read fewer bytes per step. After Phase 7 the step is bound by memory traffic, not FP64 arithmetic: the p_rgh V-cycle runs at ~75% of the bus bandwidth, and most of the remaining kernels move geometry and addressing data they could compute.

Milestone 1 (0.08 s/step, the full EB_3D_coarse tutorial in ~12 h) is the target; the user decided on 2026-10-13 to close Phase 7 (v19: FP32 default 3, safer FP32 MULES) and move here.

## What Phase 8 already has (built during Phases 6–7)

- `meshBackend auto`: single-block detection (face by face) and arithmetic cell→face connectivity (`MeshPtrs::structured`, `sideFace`).
- `StructuredMg`: the p_rgh multigrid with every level stored by direction (D, u, l), 2×2×2 aggregation, red-black Gauss–Seidel, FP32 V-cycle (default), CUDA-graph replay. The FCG's Amul already uses the finest level's direction storage.

## What is still unstructured

- Geometry: every face kernel reads Sf (3 doubles), magSf, weights, deltaCoeffs, nonOrthDeltaCoeffs, the non-orthogonal correction vectors (3 doubles), C and V as full arrays.
- Matrices other than p_rgh's (T, U, α predictor): LDU face arrays, gathered per cell.
- The smoothers' memory layout: each red-black half-sweep reads the whole level matrix (strided by colour), so a full sweep reads it twice.

## Step 0: measure (no code change to the solver)

1. Kernel table with `GPUFV_GMG_GRAPH=0` (the V-cycle's kernels listed one by one: sweep, restrictResidual, prolong, convert, denseSolve) and the default FP32 kernels; bytes per kernel from the access pattern give the achieved bandwidth (Nsight Compute is not installed; it would need sudo).
2. Geometry facts of EB_3D_coarse, checked on the host at setMesh (a report, no behaviour change):
   - is every face's Sf exactly axis-aligned (two components exactly 0)?
   - are magSf, weights, deltaCoeffs, nonOrthDeltaCoeffs and V exactly functions of the 1-D index along each direction (the same bits along the other two)?
   - are the non-orthogonal correction vectors exactly 0?

Step 0 decides how much of steps 2 and 3 can stay bitwise (type S).

### Step 0 results (2026-10-13, `build/p8_s0.log`)

**Mesh report.** EB_3D_coarse is a 45 × 45 × 180 block: 364 500 cells, 1 075 275 internal faces, 36 450 boundary faces. Its geometry is not exactly rectilinear:

- Sf has a nonzero off-axis component on 78% (x), 62% (y) and 71% (z) of the internal faces, and on 7 908 boundary faces. There are no −0 components.
- The non-orthogonal correction vectors are nonzero on every internal face. On boundary faces they are all exactly 0.
- magSf, weights, deltaCoeffs and nonOrthDeltaCoeffs are neither exact functions of the 1-D index along the face's direction nor of the 2-D index across it. They take 65–714 distinct values per direction.
- V takes 860 distinct values and is neither a function of k nor of (i, j).

Consequence: computed geometry (step 2) and skipping the non-orthogonal corrections (step 3) can't be type S on this mesh. They are type P at best, and need the §7a rule and the user's opt-in. The off-axis components are presumably blockMesh round-off; their size has not been measured. Steps 1 and 4 are unaffected.

**Kernel table with `GPUFV_GMG_GRAPH=0`** (40 steps, default FP32 kernels 3, steady-state table of 10 steps):

- Stage total 186.3 ms/step, of which p_rgh solve 104.6 ms. With the graph it is ~35 ms, so without the graph the V-cycle's ~3 000 launches per step dominate.
- `sweep<float>` 49.0 ms (2 616 launches/step, 18.7 µs/launch), `restrictResidual` 5.0 ms, `prolong` 4.0 ms, `convert` 2.9 ms, `denseSolve` 0.7 ms. That is 43.6 V-cycles per step over 6 levels: 45×45×180, 23×23×90, 12×12×45, 6×6×23, 3×3×12, 2×2×6.
- The finest level's FP32 working set (D + 3u + x + b ≈ 9 MB) fits in the 32 MB L2. So the sweeps may be L2- or launch-bound rather than DRAM-bound, and step 1's gain must be measured with the graph on, not estimated from DRAM traffic.

## Candidate steps (ranked by expected gain; gains are estimates until step 0)

| # | Item | Type | Expected gain (ms/step) | Why |
|---|---|---|---|---|
| 1 | **Blocked red-black smoother** for the GMG levels: march through z keeping a few planes in shared memory/registers, red and black half-sweeps (and the zero-guess first sweep) per pass; fuse prolongation into the first post-sweep and the residual into the last pre-sweep | S vs today's FP32 V-cycle (same per-cell arithmetic; updates within a colour are independent) | 8–12 of the ~25 in the V-cycle | sweeps are ~90% of the V-cycle's traffic; a full sweep now reads the matrix twice |
| 2 | **Computed geometry** on exact rectilinear blocks: per-direction 1-D arrays (area, weight, deltaCoeffs) instead of per-face arrays, used by gaussGrad, interpolate, snGrad, laplacian, div, reconstruct, MULES | S if step 0 finds the values exact; else P | 5–10 | geometry is 40–80 B of every face visit; gaussGrad alone is 5.9 ms/step |
| 3 | **Non-orthogonal corrections** skipped where the correction vectors are exactly 0 (p_rgh, T and U laplacians, snGrad corrected) | S only if exact zeros and signed zeros handled; else P | 3–6 | dotInterpolate (3.7 ms) and the gradients feeding it |
| 4 | **Direction storage for T and the α predictor matrices** (and their smoothers/preconditioners: DILU, symmetric GS) | S (same arithmetic, different layout) | 3–6 | T solve 7.5, α predictor 10.6 ms/step, both gathering face arrays |

Not in Phase 8: multi-block meshes (Phase 10), multi-GPU (Phase 9).

## Step 1 design: one kernel per full red-black sweep

On a 7-point stencil every neighbour of a red cell is black and vice versa. So in one Gauss–Seidel sweep (first colour, then second):

- first-colour cells read only second-colour values from **before** the sweep;
- second-colour cells read only first-colour values from **after** the first half.

A single kernel can therefore read `x_in` and write `x_out` (ping-pong buffers):

1. Each block owns an x–y tile and marches through z.
2. It computes the first colour on the tile plus a one-cell halo, redundantly, from `x_in`. It keeps planes k−1, k, k+1 in shared memory.
3. It then computes the second colour on the tile from those values and writes both colours to `x_out`.
4. No block reads anything another block writes, so there are no races and no grid-wide syncs.

The per-cell arithmetic is unchanged: the same `neighbourSum` order (−x, +x, −y, +y, −z, +z) and `s/D`. The zero-guess first sweep keeps `s = b`. The result is therefore bitwise identical to today's two half-sweeps (type S).

What it saves: the matrix (D + 3u in FP32, symmetric) and b are read once per sweep instead of once per half-sweep. The halo adds (tx+2)(ty+2)/(tx·ty) on the first colour's reads, mostly served from L2. Later, the residual restriction can be fused into the last pre-sweep and the prolongation into the first post-sweep.

Bookkeeping: with 3 pre- and 3 post-sweeps the result ends in the other buffer. The cycle therefore tracks which buffer is current per level (pointer swap, no copy), and `applyDirect` converts from it.

### Step 1 results (2026-10-13, `build/p8_s1.log`, `build/p8_s2.log`)

The fused sweep is implemented: `fullSweepKernel` in StructuredMg.cu, 16×16 tile plus halo. Its switches are:

- `GPUFV_GMG_FUSED` turns it on.
- `GPUFV_GMG_FUSED_LEVELS` limits it to the finest levels.
- `GPUFV_GMG_FUSED_TZ` sets the z-chunk.

**Bitwise:** every configuration gives time directories identical to the two half-sweeps after 40 steps, and the solver lines are identical too.

**It is slower on EB_3D_coarse.** p_rgh solve, ms/step, graph on, last 10-step table of 40 steps:

| Configuration | p_rgh solve |
|---|---|
| two half-sweeps (two runs) | 33.3, 31.7 |
| fused, all levels, tz 8 | 49.7–51.2 |
| fused, all levels, tz 2 | 40.9 |
| fused, levels 0–1, tz 2 | 40.3 |
| fused, level 0 only, tz 1 / 2 / 4 / 8 | 51.0 / 44.6 / 37.0 / 36.1 |

Why: the finest level's FP32 data (~9 MB) stays in the 32 MB L2. So halving the matrix reads saves little, while the z-march turns parallel loads into a chain of dependent steps. Half the threads also idle in each colour phase.

So the default stays the two half-sweeps (`GPUFV_GMG_FUSED` default 0). The fused sweep is kept as an opt-in for meshes whose finest level does not fit in L2. LasSim_1, at 1.35M cells and ~32 MB, is untested.

Revised outlook for Phase 8 on EB_3D_coarse:

- Steps 2 and 3 are type P at best (step 0).
- Step 4 (direction storage for the T and α matrices) is the remaining type-S candidate, but the same L2 caveat applies: 364k cells × a few FP64 arrays is close to the L2 size.

Phase 8's DRAM-traffic premise holds better for LasSim_1-size meshes.

## Verification

As in Phase 7: every step bitwise against the previous default where it is type S (s2 with the FP64 path against `ab_ref_7bb49ec`, plus the default path against the previous commit's default run), backends compared, oracle 14/14 (both backends), the 5 gates, and the stage/kernel tables. Type P steps also need the §7a rule (same residuals, ≥ 30% saving, 1 ms melt check).
