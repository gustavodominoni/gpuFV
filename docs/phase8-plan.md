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
