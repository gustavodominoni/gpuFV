# Phase 5 porting spec: incompressibleVoF after the alpha step (damBreakLaminar)

Traced from the OpenFOAM 13 sources on 2026-10-07 by the read-only source
agent (openfoam-reader), for the damBreakLaminar tutorial's settings. Its
claims cite `path:line`; the ones marked (inferred) are not read directly.

Spot-checked: `directionMixedFvPatchField.C:139-140, 161-162`
(`transform(I - valueFraction_, gradValue)` on a reused tmp, H33).

It continues `docs/phase5-alpha-spec.md`: hazards from H20 on, questions
from Q7 on. Path prefixes: `OF\` = `/opt/openfoam13/`,
`CASE\` = `OF\tutorials\incompressibleVoF\damBreakLaminar\`. The reader's
full file-key table (FR, IV, PC, VS, MP, ...) is summarised in the
citations below; the keys are OpenFOAM 13 files under
`applications/modules/{incompressibleVoF,twoPhaseSolver,twoPhaseVoFSolver,VoFSolver,fluidSolver}`
and `src/finiteVolume`.

## 1. Case settings (damBreakLaminar)

| Item | Value |
|---|---|
| Solver | incompressibleVoF |
| Time step | deltaT 0.001; adjustTimeStep; maxCo 1, **maxAlphaCo 1**, maxDeltaT 1; deltaTFactor 1.2 (default) |
| Writes | adjustableRunTime 0.05; **writePrecision 6** (comparisons need 17 or in-process dumps) |
| PIMPLE | **momentumPredictor no**, nOuter 1, nCorrectors 3, nNonOrth 0 |
| Relaxation | `equations { ".*" 1; }`, no `fields` |
| p_rgh | PCG DIC 1e-7 relTol 0.05; p_rghFinal relTol 0 |
| alpha.water | nCorrectors 2, **nSubCycles 1**, MULESCorr yes, **MULES { nIter 10; tolerance 1e-2; }**, symGS 1e-8 |
| Schemes | Euler; Gauss linear; `div(rhoPhi,U)` linearUpwind grad(U); `div(phi,alpha)` interfaceCompression vanLeer 1; **laplacian Gauss linear uncorrected; snGrad uncorrected** |
| Phases | water ρ 1000, ν 1e-6; air ρ 1, ν 1.48e-5; σ 0.07; g = (0, −9.81, 0); hRef 0 |
| Transport | laminar Stokes |
| BCs | U: walls noSlip, atmosphere pressureInletOutletVelocity. p_rgh: walls fixedFluxPressure, atmosphere **prghTotalPressure** (p0 0). alpha: walls zeroGradient, atmosphere inletOutlet (0) |
| Mesh | **5 blocks, 2-D** (not a single structured block: no GMG); about 2268 cells, 4432 internal faces (inferred; verify) |

## 2. One time step after the alpha step, in execution order

### 2.0 State built at construction that step 1 uses

- **Flux:** phi = linearInterpolate(U) & Sf, which is 0 here. rhoPhi = interpolate(ρ)·phi.
- **Buoyancy:** gh = (g & C) − ghRef and ghf = (g & Cf) − ghRef, with ghRef = −mag(g)·hRef = −0.
- **Mixture:** α2 = 1 − α1 (calculated patches); ρ and ν computed by correct().
- **Interface:** the interface is constructed with calculateK; then correctCoNum.
- **incompressibleVoF:**
  - p = p_rgh + ρ·gh;
  - pressureReference: refCell −1 (p_rgh fixes its value at the atmosphere);
  - **fv::correctPhi always runs** (pcorr solve with rAU = 1; phi −= flux). This is a no-op for U = 0, but it matters on restarts (H21).
- **Initial Δt:** min(maxDeltaT, 1) adjusted to the write interval.
- **Old-time fields:** none of U, phi, ρ have one before step 1. Each is created at its first oldTime() call.

### 2.1 Start of the step

1. **preSolve → correctCoNum** (with Δt_old, phiⁿ, αⁿ):
   - CoNum = 0.5·gMax(surfaceSum(|phi|)/V)·Δt;
   - alphaCoNum is the same with surfaceSum weighted by nearInterface = pos0(α1 − 0.01)·pos0(0.99 − α1).
2. **adjustDeltaT:**
   - dt = min(maxDeltaT, (maxCo/CoNum)·Δt, (maxAlphaCo/alphaCoNum)·Δt);
   - setDeltaT(min(1.2·Δt, dt));
   - Time::adjustDeltaT: n = label(T/Δt + 0.99), Δt = T/n. Step 1 gives 0.05/42 (inferred).
3. **runTime++; pimple.loop()**: finalIteration is true through the alpha step, prePredictor and momentumPredictor.

### 2.2 prePredictor after the alpha step

- **mixture.correct():**
  - ρ = α1·1000 + α2·1, separate unfused loops. This assignment stores ρ_0 = ρⁿ **from step 2 on**.
  - ν = ((lα·1000·1e-6) + ((1−lα)·1·1.48e-5)) / ((lα·1000) + ((1−lα)·1)), with lα = clamp01(α1).
- **rhoPhi** = alphaPhi1·1000 + alphaPhi2·1.

### 2.3 Interface quantities

- **K** = −div(nHatf), from the last correctInterface of the alpha step.
- **σK** = 0.07·K.
- **Surface tension force** = interpolate(σK)·snGrad(α1):
  - linear interpolate, fused;
  - uncorrected snGrad: nonOrthDeltaCoeffs·(α_N − α_P);
  - inletOutlet patch: ((vf·(0 − α_P))·dc) + ((1−vf)·0), with vf from the alpha step (frozen at phiⁿ for the whole PISO loop).

### 2.4 Momentum transport predict

A no-op for laminar Stokes.

### 2.5 momentumPredictor (assembly only: momentumPredictor no)

UEqn = ddt(ρ,U) + div(rhoPhi,U) + MRF + divDevTau(U), with fvModels absent.

- **a. ddt(ρ,U), Euler:**
  - diag = (rΔt·ρ)·V; source = ((rΔt·ρ_0)·U_0)·V.
  - Step 1: ρ_0 is created as a copy of the *current* ρ (H20).
  - Every fvMatrix\<vector\> constructor re-evaluates pressureInletOutletVelocity (idempotent).
- **b. div(rhoPhi,U), linearUpwind:**
  - upwind weights pos0(F); lower = −w·F, upper = lower + F, negSumDiag;
  - correction cell = (F > 0 ? own : nei) (strict >); corr = (Cf − C) & gradU (form A); boundary 0;
  - source −= V·(Σ/V).
- **c.** ddt + div combined: diagonal summed, off-diagonals copied.
- **d. MRF:** exact no-op.
- **e. divDevTau(U) → DivDevTau(ρ, U):**
  - αρν_f = interpolate(ρ·ν): the product per cell, then linear. **Recompute every step.**
  - divc(−αρν_f·dotInterpolate(Sf, dev2(T(grad U))), U), with the in-place T()/dev2 (the transpose choice: `emulatePackageTranspose`).
  - Minus laplacian(αρν_f, U), **Gauss linear uncorrected**.
  - Combined as corr − lap (lap negated).
- **f.** UEqn += divDevTau (asymmetric + symmetric).
- **g.** fvModels source: an empty matrix (no-op, but its constructor re-evaluates U's BCs).
- **h. relax(1) under "UFinal"** (".*" matches) runs fully and is **not a no-op**:
  1. D += cmptMax(cmptMag(iC));
  2. D = max(|D|, sumOff);
  3. D −= cmptMin(iC);
  4. S += (D − D0)·Uⁿ.
- **i.** No constraints.
- **j.** No solve; U stays Uⁿ.

### 2.6 Pressure corrector (p_rgh), 3 PISO correctors

**Once per step:**
- rAU = 1/A, with the boundary extrapolated.
- rAUf = interpolate(rAU), named "rAUf", reused by all correctors.

**Per corrector k = 1..3** (finalIteration false for k = 1, 2 and true for k = 3):
1. **HbyA** = constrainHbyA(rAU·H(U), U, p_rgh):
   - walls (noSlip, not assignable) take U_b = 0;
   - the atmosphere (pressureInletOutletVelocity, assignable) keeps rAU_b·H_b.
2. **phiHbyA** = flux(HbyA) + interpolate(ρ·rAU)·ddtCorr(U, phi):
   - ddtCorr (Euler): (coeff·rΔt)·(phi_0 − dotInterpolate(Sf, U_0)), with coeff = 1 − min(|phiCorr|/(|phi_0| + 1e-15), 1), 0 on non-coupled patches;
   - the coefficient is the product per cell, then interpolated.
3. **No adjustPhi** (p_rgh needs no reference).
4. **phig** = ((stf − ghf·snGrad(ρ))·rAUf)·magSf, four separate loops; uncorrected snGrad. Constant over the correctors.
5. **phiHbyA += phig.**
6. **constrainPressure** on the fixedFluxPressure walls: gradient = (phiHbyA_b − (Sf_b & U_b))/(magSf_b·rAUf_b).
7. **p_rghEqnSource** = two empty sourceProxy matrices. Their constructors are the corrector's first p_rgh updateCoeffs: **prghTotalPressure is evaluated here**, with the previous corrector's phi_b and U_b and the current ρ_b:
   `p_b = (p0 + ρ_b·((−0.5·neg(φ_b))·magSqr(U_b))) − ρ_b·((g & Cf) − ghRef)`
8. **p_rghEqn** = div(phiHbyA) − laplacian(rAUf, p_rgh) == source:
   - the **negated** uncorrected laplacian, with source −(V·(Σ/V));
   - walls: iC = −0, bC = g·grad;
   - atmosphere: iC = g·dc, bC = g·(dc·p_b);
   - setReference(−1) is a no-op;
   - solve with **p_rgh** (k = 1, 2) or **p_rghFinal** (k = 3);
   - correctBoundaryConditions: fixedFluxPressure value = p_P + grad/dc.
9. **phi = phiHbyA + p_rghEqn.flux()** (sign +). The atmosphere boundary flux is (g·dc)·p_P − g·(dc·p_b).
10. **U** = HbyA + rAU·reconstruct((phig + flux)/rAUf):
    - the flux is computed twice;
    - reconstruct uses inv(surfaceSum(SfHat·Sf)); in 2-D the zz +1/−1 trick is chosen from cell 0;
    - the assignment then U.correctBoundaryConditions() (pressureInletOutletVelocity with the new phi).
11. **Continuity errors** (cumulative at k = 3); **p == p_rgh + ρ·gh**.

### 2.7 Boundary conditions

- **U, pressureInletOutletVelocity** (directionMixed):
  - vf = neg(φ_b)·(I − n n); U_b = (I − vf)·U_P;
  - re-evaluated at every fvMatrix\<vector\> constructor (with phiⁿ) and at every U.correctBoundaryConditions (with the latest phi);
  - assignable.
- **p_rgh, fixedFluxPressure:** its gradient must be set by constrainPressure before any p_rgh matrix is built.
- **p_rgh, prghTotalPressure:** totalPressure's ρ branch minus ρ_b(g·Cf − ghRef).
- **alpha, inletOutlet:** vf frozen at phiⁿ after the alpha step.

## 3. Hazards (continuing the alpha spec)

- **H20. Step-1 and restart ρ_0:** in step 1, ρ_0 = ρ after mixture.correct. Harmless from t = 0 on damBreak, wrong for restarts unless replicated (EB_3D_coarse at t = 0.059).
- **H21.** correctPhi always runs at construction (it cleans the 6-digit phi on restarts).
- **H22. Matrix sign:** negated laplacian, source −(V·(Σ/V)), phi = phiHbyA **+** flux. The atmosphere boundary flux association is (g·dc)·p_P − g·(dc·p_b).
- **H23. Reconstruct, not grad(p):**
  - order (phig + flux)/rAUf → reconstruct → rAU·rec → HbyA + …;
  - 2-D inv trick;
  - flux computed twice.
- **H24. relax(1) changes D and S** (UFinal matched by ".*"). A and H depend on it.
- **H25. Names:** p_rgh for correctors 1 and 2, p_rghFinal for corrector 3; UFinal for relax.
- **H26. Boundary update timing:**
  - prghTotalPressure at the sourceProxy (previous corrector's φ and U_b);
  - fixedFluxPressure from constrainPressure, which must come first;
  - pressureInletOutletVelocity at every vector matrix constructor and correctBoundaryConditions;
  - the alpha inletOutlet vf frozen.
- **H27. Δt:** deltaTFactor 1.2; OpenFOAM 13 adjustDeltaT `n = label(T/Δt + 0.99)`; Courant numbers with Δt_old.
- **H28.** nearInterface comparisons are exact.
- **H29.** interpolate(ρ·rAU) in ddtCorr and interpolate(ρ·ν) in divDevTau: product before interpolation.
- **H30. Uncorrected laplacian and snGrad:** nonOrthDeltaCoeffs on internal faces, patch deltaCoeffs on boundaries.
- **H31.** linearUpwind: pos0 weights, F > 0 cell choice.
- **H32.** Summation orders and unfused field-algebra chains (ρ, ν, rhoPhi, phig, prgh value, p, (phig + flux)/rAUf, HbyA + rAU·rec, relax).
- **H33. In-place tmp reuse of cross-component operations:**
  - dev2(T(grad U)): the known package bug.
  - **New candidate: `transform(I − valueFraction_, gradValue)`** in `directionMixedFvPatchField::evaluate` and `::snGrad` (pressureInletOutletVelocity; also the laplacian's gradientBoundaryCoeffs). It reuses the vector tmp through `__restrict__` (Q7).
    - Inferred: it cannot change results where I − valueFraction is diagonal. For pressureInletOutletVelocity that is n⊗n (inflow) or I (outflow), diagonal on axis-aligned patches. So the box domains of EB_3D_coarse and LasSim_1 are unaffected even if the compiled loop is faulty; inclined patches could be.
  - The 3-D inv in reconstruct is in place; the 2-D path copies first.
- **H34.** Which library's template instances run (libtwoPhaseSolver, libVoFSolver): check with LD_DEBUG=bindings (Q8).
- **H35. Linear solvers vs the 1e-6 gate:** correctors 1 and 2 stop at relTol 0.05 with DIC-PCG, which is multicolour on the GPU; alpha symGS at 1e-8. Consider a tight-tolerance validation mode.
- **H36. 2-D:**
  - empty patches have size 0;
  - H's z component is zeroed;
  - cmptAv in A and H includes the z component of iC;
  - relax's cmptMax/cmptMin include z.
- **H37.** damBreak is 5 blocks: no GMG and no block addressing; AmgX for p_rgh.
- **H38.** writePrecision 6 in the reference.
- **H39.** Signed zeros are not decisive here.
- **H40.** ddtCorr and phig are the same in all correctors; rAU and rAUf are computed once.
- **H41.** HbyA boundary: walls take U_b; the atmosphere keeps rAU_b·H_b.
- **H42.** UEqn is assembled once per step; H(U) is recomputed per corrector.
- **H43. The alpha spec does not match damBreak:**
  - nSubCycles 1 (no subCycle);
  - **MULES nIter 10 with tolerance 1e-2**: the limiter's tolerance and early-exit path, not yet in Engine::mulesCorrect;
  - symGS 1e-8.
- **H44.** gh and ghf are exact for g along y with hRef 0.
- **H45.** Comparing against installed foamRun needs `emulatePackageTranspose`, or foamRun with tests/sourceT.

## 4. Open questions

- **Q7.** Is the package's compiled `directionMixedFvPatchField<vector>::evaluate`/`snGrad` (in-place transform) correct? Probe it as for T(), on a mesh with inclined patches. Was the Phase 1 BC check against libfiniteVolume's code or against an interposed header instance?
- **Q8.** LD_DEBUG=bindings for the templates called from libtwoPhaseSolver/libVoFSolver.
- **Q9. Answered 2026-10-07** (blockMesh + checkMesh on a copy):
  - 2268 cells, 4432 internal faces;
  - patches in order: leftWall 50, rightWall 50, lowerWall 62, atmosphere 46, defaultFaces (empty);
  - all counts even, so no scalar-epilogue faces.
- **Q10.** Can the 1e-6/50-step gate hold with multicolour DIC-PCG at relTol 0.05?
- **Q11.** Is the in-place dev2 bitwise (status: to round-off)?
- **Q12. Traced 2026-10-07** (MULES.C:44-75, MULESlimiter.C:82-86, 304-572); not yet in `Engine::mulesCorrect`:
  - **Controls:** with a `MULES` sub-dictionary, nIter = MULES.nIter (default 3) and tol = (nIter == 1 ? 0 : MULES.tolerance, default 0). Otherwise nLimiterIter and MULEStolerance.
  - **When tol != 0:** phiCorrNorm = V·(rΔt) per cell (one field op).
  - **In each pass, after the new face λ** (tol > 0):
    - internal face: res = |phiCorr_f| / min(phiCorrNorm[own], phiCorrNorm[nei]); if res > tol, maxD = max(maxD, |λ_new − λ_old|·res);
    - non-coupled boundary face: only inside the outlet test (phiBD_b + phiCorr_b > small²), res = |phiCorr_b|/phiCorrNorm[cell], same update.
  - **After the pass** (tol != 0): maxD = global max; **if maxD < tol, break**. The pass's λ is kept.
  - maxD starts at 0 in every pass. The max is order-independent (all values ≥ 0).
  - **On the GPU:** a face kernel writing |Δλ|·res or 0, a max reduction and one host synchronisation per pass.
- **Q13.** FMA forms of `I − sqr(nf)` and `neg·symmTensor` in pressureInletOutletVelocity, of the constrainPressure gradient and of prghTotalPressure's (g & Cf).
- **Q14. Answered:** gpuFV's `Session::adjustDeltaT` (session/gpuFVSession.C) reads deltaTFactor (default 1.2) and calls OpenFOAM's own `Time::setDeltaT`, so the +0.99 write-time adjustment is OpenFOAM's code. The VoF module must still provide maxAlphaCo and alphaCoNum (spec §2.1).
