# Phase 9: metal-B porting spec (decisions)

Status: 2026-10-16. This file is the decision record for porting beamWeldFoam's second metal (PR #4, `f6c23dc`). The detailed, cited expression trees are in the two reader reports. This file says which of their open points are settled, how, and the exact sequence the GPU code follows.

| File | Content |
|---|---|
| `docs/phase9-metalB-spec-partA.md` | Bulk terms: readMetalB, transport, density/viscosity/mass flux, metalProperty, T1–T4, T6 (claims marked [V]/[U], questions QA1–QA8) |
| `docs/phase9-metalB-spec-partB.md` | Surface terms: cS, ∇cS, xB, Marangoni, recoil pressure, surface tension, evaporation, T5, cold-cell ranges (questions QB1–QB6) |
| `docs/phase9-metalB-model-description.md` | The user's description of the model (the physics and intent, same source revision) |
| `docs/phase9-metalB-gpu-port.md` | The approved plan (order of work, checks, agents) |

## 1. Settled questions

| Question | Answer | How |
|---|---|---|
| `small` | DBL_EPSILON = 2.220446049250313e-16, not 1e-15 | doubleScalar.H:60, both readers |
| QB1: FMA in the CPU reference | None: 0 FMA instructions in libbeamWeldFoamMetalB.so and in the installed libbeamWeldFoam.so | objdump (build/p9_probes.sh) |
| QB2: which `fvc::average` runs | Both libraries define it as a weak symbol (either copy may bind). Both are unfused for this expression: the solver library has no FMA, and docs/fma-contraction.md settled that the package's linearInterpolate (used by fvc::average) is not fused | nm -DC |
| QA1: is metalNu bitwise ν_A where c = 0 | **No** for the tutorial: RN(RN(7900·7.6e-7)/7900) = 7.600000000000001e-07 ≠ 7.6e-07. With metal B present, ν (and μ) in pure-A cells is one rounding step off the single-metal value. The GPU reproduces this and must not shortcut it to ν_A. The model description (§"Single-metal paths") says it came out bit-identical "in these cases"; that holds only for some property values | host double arithmetic |
| QA8: renamed reference vs installed solver | Bitwise identical: 29/29 files and solver lines, 60 steps from 0 and 5 melting steps | check (a), commit 226c2da |
| HB2: the GPU's averageVol in the release build | The release build may contract `w*(vP - vN) + vN` (FvcInterpolate.cu:90) and `num += magSf*s` (FvcIntegrate.cu:258) into FMAs. The ε mask tolerates this (a threshold), cS does not | code reading |

**Decision for HB2:** a new operator `Fvc::averageVolRounded` (fv::averageVolRounded, FvcIntegrate.cu) rounds every product, sum and the division on its own in both core builds. It is used only for metal B. `averageVol` and the single-metal ε mask are unchanged (plan rule 2).
- The release-build contraction of the existing averageVol may be a small existing discrepancy from the CPU.
- Fixing it would change single-metal results. That is a separate, opt-in proposal for the user, not part of this port.

## 2. Still open: settled by stage checks against the reference dump

| Question | What the stage check compares |
|---|---|
| QA2 / HA3: are the old-time atmosphere (inletOutlet) boundary values of alpha.metalB and alpha.phase1 exact copies? | fractionOld's boundary values feed alphaPhi.metalB on the atmosphere: compare `alphaPhi.metalB` (written by writeObjects) after one step |
| QA3: the per-cell order of the surface div | `alpha.metalB` after one transport step, bitwise |
| QA5: construction-time rho/nu/rhoPhi reach only p | `p` at the start time, and step 1 |
| T5: double-average boundary values | `metalBSurfaceFraction` bitwise (also covered by the oracle's average(average(T)) check) |
| QB3 / Phase 6 Q15: the `&` and mag forms in Marangoni | `Marangoni`: same tolerance as the single-metal Marangoni |

Minor, no action: QA6 (header class check of physicalProperties.metalB), QA7 (Stokes correct is a no-op), QB6 (patch order, calculated evaluate).

## 3. Engine additions (batch 1)

| Addition | Use |
|---|---|
| `FieldOp::minimum` | `min(max(αB*, 0), α1)` (the clip) |
| `FieldOp::maxUniform` | `max(α1, small)`, `max(average(average(α1)), small)` |
| `Fvc::averageVolRounded` | both averages of cS (§1, HB2) |
| `BeamThermoCall`: `metalBVapour`, `moleFraction`, `TvapLowB`, `TvapB`, `LMB`, `AB`, `KB` | Raoult evaporation and its linearisation, partB §B6. Cold skips per metal (partB §B7). With metal B, each skip also needs LM/R finite, so that a cold metal's derivative term is ±0 and not NaN |
| `BeamMomentumCall`: `blendedMarangoni`, `solutal`, `metalBVapour`, `surfaceFraction`, `gradSurfaceFraction`, `moleFraction`, `dsigmadTDiff`, `sigmaDiff`, `TvapLowB`, `TvapB`, `LMB` | partB §B3, §B4 |

Every flag defaults to off. With all flags off the kernels run the single-metal statements unchanged.

Tests:
- `tests/unit/testFieldOps.cpp` and `tests/unit/testBeamMetalB.cpp`: with LM = 0 (exp = 1 exactly) bitwise against host implementations of the PR's expressions. With the tutorial's constants: within 1e-12, plus the identities xB = 0 → single-metal evaporation with metal A, xB = 1 → with metal B's constants, both bitwise.
- Two oracle checks: averageRounded(T) and average(average(T)).

## 4. Session sequence (beamWeldFoamModule.H), metal B present

All arithmetic follows partA/partB's trees. "[h]" is a host constant combined as OpenFOAM combines the dimensioned scalars.

**Constructor.**
- Read `constant/physicalProperties.metalB`: keys, defaults, switches and fatal error as in partA §2.1. Remove the "second_metal_ignored" warning (gpuFVSession.C) on this branch.
- Require `alpha.metalB` at the start time.
- When any switch is on, register the interpolationSchemes entry `gpuFV:metalBUpwind` = `upwind`. This goes through a new list of extra scheme entries in incompressibleVoFSolver, which is empty without metal B.

**initialize()**, after the base's: partA §2.2–2.3, in order:
1. `metalBFraction` (E1);
2. rho (E9), nu with "nu.num" (E14);
3. TSolidus, TLiquidus with metalProperty;
4. ε;
5. updateProperties;
6. `p = p_rgh + rho*gh`.

The fractions cS, ∇cS and xB computed here are dead. They are recomputed before use; compute them anyway, so their written values are defined.

**prePredictor()**, step start:
- `alpha.metalB_0 ← alpha.metalB`, internal and boundary, as for alpha1.
- After the base's prePredictor (alpha step, mixture, rhoPhi):
  1. transportMetalB: E2 → E3 → E7 and the BCs (partA §3.2);
  2. correctMetalBFraction: E1, then cS / ∇cS / xB (partB §B2);
  3. correctMetalBDensity: rho, rhoPhi, nu, "nu.num" (partA §3.4);
  4. **then** the step-1 `rho0 ← rho` copy (T1, HA1). In incompressibleVoFSolver this copy moves behind a hook that runs after the derived solver's corrections. Moving a copy changes no single-metal value.
- Then gradAlpha1, updateProperties with metalProperty (partA E16), the BeamMomentumCall flags, and the heat source.

**surfaceTensionForce()**, with metalBSigma: partB §B5, `interpolate((σK)·(1 + cS·r))·snGrad(α1) + interpolate(pVap)·snGrad(α1)`.

**thermophysicalPredictor()**: the BeamThermoCall flags. μ stays "nu.num" (T6).

**Written fields:** alpha.metalB and metalBFraction, as the CPU writes them.

## 5. Validation targets (from the model description)

- **Metal-B volume:** within 0.003 % of its start value over 3 ms of EB_3D_dissimilar on the CPU. The VoF metal volume itself drifts 0.007 %.
- **Temperature correctors:** about 6 per step during keyholing.
- **CPU cost of the two-metal terms:** −0.5 % to +1.6 % per step. The GPU's added step time is measured, not assumed.

## 6. Results before the merge into main (2026-10-19)

**Checks** (all scripted; `tests/run_all.sh` runs the second one):

| Check | Result |
|---|---|
| Single metal, branch vs main (EB_3D_coarse, 40 melting steps, default and FP64) | All written fields and solver lines bitwise identical. Only Tmax's header differs: it now carries dimTemperature |
| `tools/metalB_reference/check_from0.sh`: EB_3D_dissimilar, 60 steps from t = 0, GPU vs the CPU reference | Within 1e-8 of each field's scale. With every speed-up off (GPUFV_SPEEDUP=0), the same files bit for bit |
| `check_restart.sh`: 1 step from a 1 ms two-metal state, tight solvers | T 3.9e-10, U 2.9e-8, p 1.7e-11 |
| Speed-ups off vs on, two metals (23 steps from EB_3D_coarse_dissimilar's 1 ms state) | Bitwise identical: 32 files and the solver lines |
| Metal-B volume over 1 ms (EB_3D_coarse_dissimilar from 0) | +4.1e-6 relative (phase 1: −7.5e-7) |

**Ratio fields.** metalBFraction, metalBSurfaceFraction, metalBMoleFraction and ∇cS differ from the CPU by O(1) only in gas cells (α1 < 1e-6, worst at α1 ≈ 1e-16 … 1e-23).
- There, alphaB/max(α1, small) divides round-off-level values.
- In interface cells (1e-6 ≤ α1 < 0.01) the differences are ≤ 3.8e-8; at α1 ≥ 0.01 they are ≤ 1e-12. T and ν agree everywhere (restart state, `build/mb_mask_check.py`).

**Speed** (EB_3D_coarse_dissimilar, GPUFV_STAGE_TIMING):
- Over the first 1 ms from t = 0, two metals took +17 % per step against EB_3D_coarse with one metal (0.110 vs 0.094 s/step). Two causes:
  - 160 of the 7337 steps reach the ε loop's cap of 101 iterations (none with one metal), against 6–7 iterations otherwise;
  - metal B's own operations.
- Since commit 3aa6651, metal B's elementwise chains run as fieldProgram passes (GPUFV_SPEEDUP bit 16):
  - transport, fractions and density: 4.1 → 3.4 ms per step;
  - properties: 3.4 → 1.8 ms.
- On the same state without the capped steps, two metals cost about +6 % per step over one metal. The remaining metal-B work is mostly the four rounded averages for cS (≈ 1 ms).

**Open after the merge:**
- Whether the CPU reference also reaches the ε cap on EB_3D_dissimilar-type states. The model description reports about 6 correctors per step. This belongs to the melting-loop (ε cap) diagnosis.
- The longer validation run (D3, a CPU run of EB_3D_dissimilar to 3 ms) is on hold, at the user's call.
- UI pages for metal B (Materials column, plate region).
