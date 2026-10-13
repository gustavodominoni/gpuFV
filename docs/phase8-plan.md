# Phase 8 plan: structured fast path (draft, 2026-10-13)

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

## Candidate steps (ranked by expected gain; gains are estimates until step 0)

| # | Item | Type | Expected gain (ms/step) | Why |
|---|---|---|---|---|
| 1 | **Blocked red-black smoother** for the GMG levels: march through z keeping a few planes in shared memory/registers, red and black half-sweeps (and the zero-guess first sweep) per pass; fuse prolongation into the first post-sweep and the residual into the last pre-sweep | S vs today's FP32 V-cycle (same per-cell arithmetic; updates within a colour are independent) | 8–12 of the ~25 in the V-cycle | sweeps are ~90% of the V-cycle's traffic; a full sweep now reads the matrix twice |
| 2 | **Computed geometry** on exact rectilinear blocks: per-direction 1-D arrays (area, weight, deltaCoeffs) instead of per-face arrays, used by gaussGrad, interpolate, snGrad, laplacian, div, reconstruct, MULES | S if step 0 finds the values exact; else P | 5–10 | geometry is 40–80 B of every face visit; gaussGrad alone is 5.9 ms/step |
| 3 | **Non-orthogonal corrections** skipped where the correction vectors are exactly 0 (p_rgh, T and U laplacians, snGrad corrected) | S only if exact zeros and signed zeros handled; else P | 3–6 | dotInterpolate (3.7 ms) and the gradients feeding it |
| 4 | **Direction storage for T and the α predictor matrices** (and their smoothers/preconditioners: DILU, symmetric GS) | S (same arithmetic, different layout) | 3–6 | T solve 7.5, α predictor 10.6 ms/step, both gathering face arrays |

Not in Phase 8: multi-block meshes (Phase 10), multi-GPU (Phase 9).

## Verification

As in Phase 7: every step bitwise against the previous default where it is type S (s2 with the FP64 path against `ab_ref_7bb49ec`, plus the default path against the previous commit's default run), backends compared, oracle 14/14 (both backends), the 5 gates, and the stage/kernel tables. Type P steps also need the §7a rule (same residuals, ≥ 30% saving, 1 ms melt check).
