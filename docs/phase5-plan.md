# Phase 5 work plan: two-phase VOF (incompressibleVoF on the GPU)

Draft of 2026-10-07. Builds on the Phase 4 incompressibleFluid module and
on the traced spec of the alpha step (`docs/phase5-alpha-spec.md`, cited
below as §/H/Q).

## Gate (from docs/plan.md)

- damBreak (OpenFOAM's laminar tutorial) against serial foamRun: the first
  50 steps agree to ≤ 1e-6 relative.
- α stays within [0, 1].
- Volume-fraction drift ≤ 1e-10 relative per step.
- Later checks: static droplet (Laplace jump σ/R within 1%), rising bubble
  (Hysing et al. 2009, case 1).

## Progress (2026-10-07)

- **Done and oracle-checked bitwise:** `Engine::mulesCorrect`, `Engine::interfaceCompression`, `Engine::interfaceNormal` (docs/status.md, Phase 5).
- **Spec of the rest of the VoF step** for damBreakLaminar: `docs/phase5-vof-step-spec.md`. What it changes in this plan:
  - **MULES:** damBreak uses `MULES { nIter 10; tolerance 1e-2; }`. The limiter's tolerance and early-exit path must be added to `mulesCorrect` (H43, Q12).
  - **Sub-cycling:** damBreak has nSubCycles 1, so no sub-cycling. EB_3D_coarse has 3.
  - **Mesh:** damBreak is 5 blocks, so p_rgh goes to AmgX, not GMG (H37).
  - **Atmosphere p_rgh BC:** **prghTotalPressure**, a new BC type for the GPU (totalPressure's ρ branch minus ρ_b(g·Cf − ghRef)).
  - **Pressure equation:** negated laplacian; phi = phiHbyA **+** flux; U from reconstruct((phig + flux)/rAUf) (H22, H23).
  - **relax(1)** under UFinal is not a no-op (H24).
  - **New in-place candidate (Q7):** directionMixed's `transform(I − valueFraction, gradValue)`. It can only matter on inclined patches (inferred), not on the user's box domains.

## Progress (2026-10-08)

- **MULES tolerance and early exit:** done, bitwise (commit 9c7ac5c).
- **incompressibleVoF module** (`session/incompressibleVoFModule.C`, commits 1a83a63, ac5b082): alpha predictor with sub-cycling, mixture, VoF momentum, the p_rgh correctors, prghTotalPressure, constrainPressure.
- **The damBreak gate** (`tests/run_dambreak.sh`, tight solvers):
  - **1e-6 over the first 50 steps: met.** 80 steps within 1.1e-7; with 3 alpha sub-cycles, 82 steps within 6.2e-7. Identical Δt sequences.
  - **α in [0, 1]: met** to round-off, as OpenFOAM: [−3.6e-18, 1 + 1.2e-11] (OpenFOAM [−8.5e-19, 1 + 9.7e-12]).
  - **Volume drift ≤ 1e-10 per step: met**, at most 3.5e-12 (OpenFOAM 3.5e-12).
- **With the tutorial's loose solver settings** the fields differ by 1e-3 to 3e-2 after 80 steps. p_rgh's relTol 0.05 contributes most (2.6e-2). The red-black alpha symGS at tolerance 1e-8 alone gives 3.5e-3 (decision 2(a): measured). Drift is then about 3e-8 per step on both sides.
- **Interface Courant number and volume-fraction log on the device:** done (5c08f45).
- **Closed domains** (p_rgh reference): done (7076490).
- **Static droplet:** GPU = foamRun (same jump to 7 digits). Both are about 12% under σ/R at water/air properties (Laplace number about 1.4e6); the 1% criterion needs a better-posed case.
- **Rising bubble** (Hysing case 1, h = 1/40): GPU = foamRun to 1.4e-8 at t = 0.5. OpenFOAM to t = 3 is 1.6% under Hysing's centroid at this resolution.
- **Next:** run_dambreak in tests/run_all.sh; the GPU bubble to t = 3 (minutes of GPU time); small-mesh speed (p_rgh DIC-PCG synchronisation); contact angles if needed; Phase 6.

## What exists already

- **Operators:** interpolation upwind, linear, linearUpwind and vanLeer; fvm ddt/div/laplacian/Sp/Su/SuSp; surfaceIntegrate, grad, flux, ddtCorr; field algebra (fieldOp).
- **Boundary conditions:** inletOutlet, pressureInletOutletVelocity, fixedFluxPressure, totalPressure, zeroGradient, fixedValue, noSlip, slip (Phase 1). They are not yet exercised by a solver module: incompressibleFluid refuses fixedFluxPressure.
- **Linear solvers:** GMG for p_rgh on single blocks (AmgX otherwise); smoothSolver symGS, which now sweeps components together and uses block addressing on structured meshes.
- **Time loop:** foamRun semantics (adjustable Δt, write times).

## Work breakdown, in order

1. **Alpha step** (the spec, §2.2–2.6):
   1. Sub-cycling in the session: a sub-cycle time state with Δt/3 computed as a double division, the old-time bookkeeping (H2), and the accumulated flux with weight (Δt/3)/Δt (H1).
   2. MULESCorr predictor: Euler ddt plus upwind div (hard-wired schemes, not fvSchemes), solved with `alpha.phase1Final`.
   3. The interfaceCompression interpolation scheme: vanLeer plus the compression term, vfc forced to 0 on non-coupled patches, clamped to [0, 1]. It needs the registered nHatf from calculateK (H3).
   4. The MULES limiter and correct (§2.6) as face and cell kernels.
      - The limiter sums follow the order of H6: internal faces by index (gather per cell, sorted), then patches 0→4.
      - Ternary min/max, not fmin/fmax (H5).
      - Exactly nLimiterIter passes.
   5. calculateK (nHatf, K) with δN from the host (H16).
   6. The second corrector's ½ relaxation, and the boundary update order of H13.
2. **Mixture and fluxes:** ρ, ν (clamped α), rhoPhi; alpha Courant number for maxAlphaCo.
3. **Momentum:**
   - ddt(ρ, U), div(rhoPhi, U) and DivDevTau(ρ, U), with the transpose choice below;
   - surface tension: (σK) snGrad(α) on faces;
   - gh/ghf, phig.
4. **Pressure (p_rgh):** fixedFluxPressure through constrainPressure (snGrad set from phiHbyA and phig), totalPressure, the p_rgh/p relation, needReference. The 3 PISO correctors share one pressure matrix per step, so the GMG hierarchy can be reused.
5. **Validation tooling:**
   - damBreak run scripts (package and source variants as in tests/run_piso.sh);
   - per-stage dumps of foamRun intermediates (alphaPhi1, nHatf, α after each corrector, rhoPhi) to localise differences (Q5).

## Decisions (the user, 2026-10-07)

1. **The transpose bug: follow OpenFOAM's sources** (correct) by default.
   - The package's behaviour stays available with `GPU { emulatePackageTranspose yes; }` for comparisons with the user's existing runs.
   - Validation against CPU runs uses foamRun with `tests/sourceT` preloaded.
   - Cause (docs/status.md, Phase 4): undefined behaviour in OpenFOAM, an in-place `T()` on a reused tmp through `__restrict__` pointers. The package's compiled loop exposes it.
2. **The alpha equation's symGS: keep red-black and measure** its effect on the damBreak gate.
   - Only if the gate fails because of it: a wavefront (hyperplane) order on structured blocks, which reproduces OpenFOAM's sequential sweep (inferred, needs a test).

## Risks

- **FMA forms** not yet determined: Q1–Q4. The oracle (`gpuFVOracle -diagnose`), now built with hidden visibility, compares against the package's compiled code.
- **Further package-binary surprises** like `T()`. Q5's intermediate dumps localise them.
- **Serial vs parallel:** processor patches change compression and the limiter (H12). Compare against serial OpenFOAM only.
