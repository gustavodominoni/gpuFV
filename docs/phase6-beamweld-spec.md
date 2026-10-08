# Phase 6 porting spec: beamWeldFoam step on EB_3D_coarse, as a difference from incompressibleVoF

Traced on 2026-10-08 by the read-only source agent (openfoam-reader) from the beamWeldFoam sources, the OpenFOAM 13 sources and the case files. Claims cite `path:line`; anything not read directly is marked **(inferred)**. This document extends `docs/phase5-alpha-spec.md` (H1–H19, Q1–Q6) and `docs/phase5-vof-step-spec.md` (H20–H45, Q7–Q14). Hazards here start at H46 and questions at Q15.

## Status (2026-10-08, main session)

- **Q15 answered:** `objdump -d libbeamWeldFoam.so` contains **no** FMA instruction (0 `vfmadd`/`vfmsub`/`vfnmadd`); `exp` and `cos` are calls to glibc. beamWeldFoam's own expressions round every operation.
- **Q17, partly answered** (`apps/gpuFVBeamCheck`, `tests/run_beam_check.sh`, in run_all): on step 61 of EB_3D_coarse (steps 60 and 61 written by the deterministic serial runs `reference/EB_3D_coarse_dump` and `_dump2`):
  - cp, kappa, rhok, TSolidus, TLiquidus, LatentHeat and beta are **bitwise** (engine field algebra in updateProperties' operation order);
  - sourceTerm is within 1 ulp (2e-17 relative; CUDA exp vs glibc, H51/Q16), with the same 5907 nonzero cells.
- **H48 confirmed:** on the user's 0.059 restart, the written fields 5 steps later cannot reproduce cp/kappa/rhok from the written epsilon1, because the constructor replaced it.
- The heat source (H59) currently uses CUDA exp on the device (1 ulp), not the host route.
- **thermophysicalPredictor checked on step 61** (gpuFVBeamCheck, in run_beam_check):
  - an OpenFOAM replica of the first-iteration TEqn, built in the check from the same fields with OpenFOAM's operators, reproduces beamWeldFoam's written Temperature **bitwise** after its own PBiCGStab DILU solve. §7 is therefore complete for a step without phase change or evaporation;
  - the engine's TEqn (relaxed, iteration 1) is **bitwise** equal to it: diag, upper, lower, source, and the internal and boundary coefficients of every patch;
  - ViscousDissipation, TRHS, Qv and epsilon1 are bitwise; T is within 1.6e-10 and gradT within 1.6e-9 relative at tolerance 1e-12, and within 9.7e-13 and 9.4e-12 at 1e-16 (H64: the multicolour DILU path converges at a half step where OpenFOAM's does not);
  - on this step ε stays 0, no cell is near the solidus (max T 330 K) and Qv = 0, so the latent and evaporation linearisations are exercised only with zero coefficients.
- **Melting step checked** (`reference/EB_3D_coarse_melt`, from `scripts/melt_pair.sh`): a serial restart of beamWeldFoam from the user's t = 0.059, writing every step with writePrecision 17. The check uses the second step after the restart, 0.05900015791 → 0.05900031722 (max T 3730 K, 6 ε iterations, evaporation active):
  - the check's CPU replica runs the whole ε-corrector loop with OpenFOAM's operators and reproduces beamWeldFoam's written Temperature and epsilon1 **bitwise**. §7 is complete, including the latent and evaporation linearisations;
  - the engine's first relaxed TEqn is bitwise in diag, upper, lower and every boundary coefficient. 6 source values differ by 1 ulp (Qv's CUDA exp, H51);
  - the engine takes the same 6 ε iterations, and its residual matches to 7 digits;
  - with both linear solvers at 1e-16, engine T = replica T to 6.5e-12 relative and ε to 7.9e-15;
  - at the case's tolerance (1e-12), engine T differs from the written T by 5.5e-8 relative. That is beamWeldFoam's own noise floor: the replica solved to 1e-16 moves 3.6e-8 from the written T. The latent linearisation makes the normFactor large (4.8e8), so a 1e-13 normalised residual allows ~1e-4 K;
  - momentum sources: DC and pVap are bitwise (pVap includes exp). Marangoni agrees to 3.5e-16 relative (1–2 ulp; `&` or mag in OpenFOAM's FMA library, the open part of Q15).
- **Full GPU step** (`session/beamWeldFoamModule.H`, `gpuFVRun -solver beamWeldFoam`; `tests/run_beam_step.sh`): one step from the melting restart, against foamRun from the same files.
  - The restart needed fv::correctPhi at construction (H21, now ported). The pcorr residual is identical (0.99997644964854349).
  - At the case's tolerances: properties ~2e-9, p_rgh 2.7e-8, T 7.1e-7, U and phi 1e-5.
  - With every linear solver at 1e-16 on both sides (`TIGHT=1`): U 1.5e-8, phi 7.6e-9, T 5.8e-10, p_rgh 2.0e-11, α 6.0e-13, ε 9.7e-15. Properties, Qv, TRHS, Marangoni and ViscousDissipation are within 4e-12; DC and pVap are bitwise. So the step is correct, and the 1e-5 at the case's tolerances is the solvers' stopping points (amplified by the Marangoni-driven melt flow).
  - GPU step 0.36–0.41 s; serial foamRun ~5 s per step.
  - The tight step is a run_all gate.
- **Gates** (run_beam_check): the matrix must be bitwise, with the source allowed 1e-15; the ε iteration counts must be equal; engine against replica at 1e-16, T 1e-10; against the written fields, solver noise floor bounds (T 2e-7, gradT 1e-6, TRHS 1e-7, Qv 1e-5).
- **H66.** `uniform/time`'s `deltaT` and `deltaT0` are written with writePrecision digits (10 here), unlike `value`. Step 61's exact Δt is 1.2·Δt(step 60) (adjustDeltaT at Co ≈ 0, writeControl timeStep), with Δt(step 60) taken from the dump's full-precision `system` file. run_beam_check passes it as `GPUFV_DELTAT`.
- **H67.** The normalised residual's normFactor uses gAverage(ψ), which OpenFOAM sums sequentially. For TEqn the terms |Aψ − sumA·avg| are differences of numbers about the size of the ddt diagonal times T, so the engine's tree-summed average moves the initial residual by about 2.6e-7 relative (0.04183630463 vs 0.04183631544) on a bitwise-identical matrix. Matching would need OpenFOAM's sequential order for the sum of ψ.
- **Engine fix (2026-10-08):** fvMatrix relax `S += (D − D0)·ψ` and the source updates `S ± V·su` were contracted into FMAs in the release build. OpenFOAM computes those products as separate fields, so the products are now rounded first (`__dmul_rn`).

**Path prefixes**
- `BWF\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\OpenFOAM\gustavodominoni-13\beamWeldFoam\applications\solvers\beamWeldFoam\`
- `OF\` = `\\wsl.localhost\Ubuntu-26.04\opt\openfoam13\`
- `CASE\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\cases\EB_3D_coarse\`

**beamWeldFoam files:** BW = `BWF\beamWeldFoam.C`, BH = `BWF\beamWeldFoam.H`, UP = `BWF\updateProperties.C`, HS = `BWF\heatSource.C`, MP = `BWF\momentumPredictor.C`, TP = `BWF\thermophysicalPredictor.C`, PC = `BWF\pressureCorrector.C`.

**OpenFOAM files:**

| Key | Path |
|---|---|
| FR | `OF\applications\solvers\foamRun\foamRun.C` |
| IV | `OF\applications\modules\incompressibleVoF\incompressibleVoF.C` |
| TPS | `OF\applications\modules\twoPhaseSolver\twoPhaseSolver.C` |
| TPC | `OF\applications\modules\twoPhaseSolver\pressureCorrector.C` |
| VMP | `OF\applications\modules\VoFSolver\momentumPredictor.C` |
| VS | `OF\applications\modules\VoFSolver\VoFSolver.C` |
| TVS | `OF\applications\modules\twoPhaseVoFSolver\twoPhaseVoFSolver.C` |
| FM | `OF\src\finiteVolume\fvMatrices\fvMatrix\fvMatrix.C` |
| FMS | `OF\src\finiteVolume\fvMatrices\fvMatrix\fvMatrixSolve.C` |
| SUP | `OF\src\finiteVolume\finiteVolume\fvm\fvmSup.C` |
| EU | `OF\src\finiteVolume\finiteVolume\ddtSchemes\EulerDdtScheme\EulerDdtScheme.C` |
| GF | `OF\src\OpenFOAM\fields\GeometricFields\GeometricField\GeometricField.C` |
| OTF | `OF\src\OpenFOAM\fields\OldTimeField\OldTimeField.C` |
| SOL | `OF\src\OpenFOAM\matrices\solution\solution.C` |
| SC | `OF\src\OpenFOAM\primitives\Scalar\Scalar.H` |
| DS | `OF\src\OpenFOAM\primitives\Scalar\doubleScalar\doubleScalar.H` |
| BUO | `OF\src\finiteVolume\cfdTools\general\buoyancy\buoyancy.C` |
| AVG | `OF\src\finiteVolume\finiteVolume\fvc\fvcAverage.C` |
| GCS | `OF\src\finiteVolume\finiteVolume\convectionSchemes\gaussConvectionScheme\gaussConvectionScheme.C` |
| IP | `OF\src\twoPhaseModels\interfaceProperties\interfaceProperties.C` |

**Note on the source.** This beamWeldFoam is a refactored OpenFOAM 13 module (`class beamWeldFoam : public incompressibleVoF`, BH:83-86). It is not the original monolithic beamWeldFoam. Everything below is from this source tree.

---

## 1. Scope and case settings

**Traced:** one call of each override in one time step: prePredictor (after the alpha step), momentumPredictor, thermophysicalPredictor and pressureCorrector. Also the constructor state that step 1 depends on (restart included). Serial only.

| Item | Value | Cite |
|---|---|---|
| Mesh | 1 block, 45×45×180 hexes over 3×3×6 mm, 364,500 cells, 8,100 columns | blockMeshDict:17,30-44 |
| Patch order | 0 lowerWall (wall, y = 3 mm) 8100; 1 atmosphere (y = 0) 8100; 2 rightWall 8100; 3 leftWall 8100; 4 frontAndBack 4050 | polyMesh/boundary:17-50 |
| g | (0 9.81 0): gravity points to +y, so the beam side (atmosphere, y = 0) is "low y". No hRef file, so ghRef = −0 | constant/g:18; BUO:48-74 |
| Phases | phase1: ρ 4500, ν 2e-6, cp 1100, cpsolid 520, κ 35, κsolid 20, Tsol 1878, Tliq 1933, L 360000, β 8e-6. phase2: ρ 0.1, ν 1.48e-5, cp 500, cpsolid 500, κ 0.016, κsolid 0.016, Tsol 1.0, Tliq 10.0, L 1.0, β 1e-5 | physicalProperties.phase1/2:17-48 |
| phaseProperties | σ 1.5; dsigmadT −4.5e-4; p0 1e5; Tvap 3560; Mm 0.446; LatentHeatVap 4.7e6 | phaseProperties:19-37 |
| Hard-coded constants | R = 8.314, TSmooth = 50, Darcy large = 1e6, Darcy small = 1e-12, deltaN = 1e-8/pow(average(V), 1/3) | BW:334-343 |
| PIMPLE | momentumPredictor no; nOuter 1; nCorrectors 3; nNonOrth 0; pRefCell/pRefValue 0 (unused: p_rgh fixes its value) | fvSolution:84-92 |
| Relaxation | `equations { ".*" 0.99; }`; no `fields` entry | fvSolution:121-127 |
| Solvers | p_rgh(Final): GAMG DICGaussSeidel, 1e-12, relTol 0. U: symGS 1e-12 (never solved). Temperature(Final): PBiCGStab DILU, 1e-12, relTol 0. alpha: Phase 5 spec | fvSolution:44-77 |
| MELTING | minTempCorrector 1; maxTempCorrector 100; epsilonTolerance 1e-9; epsilonRelaxation 0.95; HS_a 0.00018; HS_bg 0.0; HS_velocity 0.04166666; HS_lg 0.001; HS_Q 700.0; HS_deposition_cutoff 0.05; Oscillation_Amplitude 0.0; Oscillation_Frequency 0.0; Y_R 0.2; focY 0.0165; foc_shift_vel 0.0; Q_ramp_rate 2500.0; tshift 2.5. `HS_c` present but never read | fvSolution:94-119; BW:105-127 |
| MELTING defaults | damperSwitch **false**; writeDiagnostics **true**; latentHeatLinearisation **true**; evaporationLinearisation **true** | BW:129-138 |
| Schemes | ddt Euler; grad Gauss linear; **laplacian Gauss linear corrected; snGrad corrected**; interpolation linear | fvSchemes:18-69 |
| Divergence schemes | `div(rhoPhi,U)` linearUpwind grad(U); `div(phi,alpha)` interfaceCompression vanLeer 1; `div((interpolate(cp)*rhoPhi),Temperature)` **Gauss upwind**; `div(rhoPhi,epsilon1)` **Gauss linear**; `div(((rho*nuEff)*dev2(T(grad(U)))))` Gauss linear | fvSchemes:35-53 |
| Time | Δt₀ 1e-12; maxCo 0.2; maxAlphaCo 0.1; maxDeltaT 4e-7; write every 1e-3, **binary**, so written doubles are exact | controlDict:28-53 |
| BCs | **T:** left/right/frontAndBack zeroGradient; lowerWall and atmosphere fixedGradient −100. **U:** slip; atmosphere pressureInletOutletVelocity with **tangentialVelocity (0 0 0)**. **p_rgh:** fixedFluxPressure; atmosphere **totalPressure** p0 0. **α:** zeroGradient; atmosphere inletOutlet 0 | 0/*, initial/alpha.phase1 |
| Initial fields | T uniform 301.3; p_rgh 1e5; α1 = 1 for y ∈ [1, 3] mm | 0/Temperature:19; 0/p_rgh:19; setFieldsDict:27-34 |
| Transport | laminar | momentumTransport:17 |

---

## 2. Overrides and the call order of one step

### 2.1 What beamWeldFoam overrides (BH:304-381)

| Member | Base | Behaviour |
|---|---|---|
| `read()` | extends `twoPhaseSolver::read` (TPS:41) | Base, then MELTING (BW:101-143); called from the constructor only (inferred) |
| `motionCorrector()` | extends VoFSolver's | Rebuilds the columns only if `mesh.changing()` (BW:598-627); no-op here |
| `prePredictor()` | **extends** `incompressibleVoF::prePredictor` | Base, then gradAlpha1, updateProperties, updateHeatSource (BW:630-645) |
| `surfaceTensionForce()` | **replaces** TVS:74-78 | BW:648-656 |
| `momentumPredictor()` | **replaces** VMP:33-69 | MP:34-100 |
| `thermophysicalPredictor()` | **replaces** the empty IV:159-160 | TP:35-312 |
| `pressureCorrector()` | **replaces** IV:153-156 / TPC:41-148 | PC:39-152 |

Not overridden: preSolve, postSolve (VS:199-254), momentum and thermophysical transport predictor/corrector (laminar, empty), alphaPredictor, correctCoNum.

### 2.2 One step (FR:122-193)

1. `preSolve` → correctCoNum; `adjustDeltaT`; `runTime++` (Phase 5).
2. `pimple.loop()`, one outer iteration; finalIteration true.
3. `moveMesh`, `motionCorrector`: no-ops. `fvModels().correct()`: none.
4. **`beamWeldFoam::prePredictor`**: `incompressibleVoF::prePredictor` (alphaPredictor; mixture.correct; rhoPhi = alphaPhi1·ρ1 + alphaPhi2·ρ2), then `gradAlpha1_ = fvc::grad(alpha1)` (BW:638), `updateProperties()` (BW:641), `updateHeatSource()` (BW:644).
5. momentumTransportPredictor: no-op.
6. **momentumPredictor** (§6).
7. **thermophysicalPredictor** (§7), **before** the pressure corrector (FR:162-175): it sees U^n, phi^n and pVap(T^n).
8. **pressureCorrector** (§8).
9. `postSolve` → `divU.clear()`; `runTime.write()`.

---

## 3. Fields and state

### 3.1 Registered fields added by beamWeldFoam (BW:345-526)

Patch types are `calculated` unless stated.

| Field | Written by | Read by | Notes |
|---|---|---|---|
| `Temperature` | TEqn.solve | everything thermal | Old time = T^n (first `oldTime()` of the step, OTF:257-272, 322-357); prevIter per ε iteration, never read |
| `cp`, `kappa` | UP:39-45 | TP:47-48, 87 | **Fixed during the ε loop** |
| `TSolidus`, `TLiquidus`, `LatentHeat`, `beta` | UP:47-50; BW:561-562 | UP, TP | |
| `rhok` | UP:53-59 | PC:57, 129, 140 | Boundary values matter: snGrad(ρ·rhok) |
| `DC` | MP:39-41 | MP:71 | |
| `epsilon1` | **constructor BW:564-569 overwrites any value read**; TP:217-241 | UP, TP | Old time via `fvc::ddt(rho, ε)` (TP:125); boundary values through the field algebra (H49) |
| `epsilon1mask` (NO_WRITE) | UP:76-88 (internal loop) | MP:40-41; UP:91-92 | **Boundary values always 0** (H49) |
| `gradT` (AUTO_WRITE always) | TP:311 at the end of the step | MP:48 in the **next** step | State across steps; restarts need the file |
| `sourceTerm` | HS:284-341 | TP:90 | |
| `TRHS` | TP:45, 123-125 | TP:152 | |
| `Tcorr` (NO_WRITE) | TP:144 | TP:174, 223, 237 | |
| `ViscousDissipation` | TP:72 | TP:88 | |
| `Marangoni` (vector) | MP:47-48 | MP:72 (internal only) | |
| `pVap` | MP:57-64 | BW:654 (interpolate: boundary values used) | From T^n |
| `Qv` | TP:141 each ε iteration | TP:151, 187 | |
| `damper`, `thermalDamper` | only if damperSwitch (false) | BW:655; TP:151, 199 | zeroGradient, exactly 1 |
| `gradAlpha1` (vector) | BW:506, BW:638 each step | MP:44-45; TP:50 | |
| `ddte1` | TP:307 | diagnostic | |
| `nneps1`, `BeamProfile`, `Num_divU` | write time only | none | BeamProfile is a bitwise oracle (Q17) |
| `xcoord`, `zcoord`, `yDim` | constructor (HS:210-238) | HS | |
| `phaseChange` | TP:108-113, 162-167 | TP | Local to the step |

**Buoyancy members are overwritten:** `buoyancy.gh` and `buoyancy.ghf` (`buoyancy.H:96-99`) are set at UP:91-92 every step and at construction; the baseline's `(g & C) − ghRef` (BUO:76-78) never survives into a step.

### 3.2 Temporaries per step

- **momentumPredictor:** magGradAlpha, nHatM (MP:44-45).
- **thermophysicalPredictor, constant through the ε loop:** rhoCp, rhophicp, magGradAlpha, limitedAlpha1, mu, gradU, tau, TEqnConst, deltaTm, rhoByDeltaT (TP:47-104).
- **Per ε iteration:** evapRamp, QvFull, latentCoeff, dQvdT, evapCoeff, TEqn (TP:129-200).
- **pressureCorrector:** rAUf, phig (PC:49-59). **updateProperties:** e1temp (UP:70).

### 3.3 Constructor and restart state (BW:176-587)

1. `incompressibleVoF(mesh)`: mixture, p = p_rgh + ρ·gh with the unmasked gh, correctPhi (IV:46-120).
2. `read()`; `findUniqueCoordinates`, `buildCellColumns`, `calcCellGeometry` (BW:551-557).
3. `TSolidus_`, `TLiquidus_` from α (BW:561-562).
4. **ε1 = max(min((T − TSol)/(TLiq − TSol), 1), 0)** (BW:564-569).
5. `updateProperties()` (BW:571).
6. **`p = p_rgh + rho*buoyancy.gh`**: masked gh, **without rhok** (BW:574). needReference block skipped.

---

## 4. updateProperties (UP:35-93), every step after the alpha step

GeometricField algebra: **one loop per operator, internal and boundary values both, nothing fused**. ε is ε^n, α is α^{n+1}, T is T^n.

1. **cp** = ((ε·((α1·cp1) + (α2·cp2))) + ((1.0 − ε)·((α1·cp1s) + (α2·cp2s)))) (UP:39-41). **kappa** likewise (UP:43-45). *(Bitwise in gpuFVBeamCheck.)*
2. TSolidus, TLiquidus, LatentHeat, beta = (α1·v1) + (α2·v2) (UP:47-50). *(Bitwise.)*
3. **rhok** = 1.0 − max(((ε·β)·(T − TSol)), 0) (UP:53-59); `max` is a ternary (DS:97-106). *(Bitwise.)*
4. Write time only: nneps1 = grad(ε)/(mag(grad ε) + δN) (UP:62-67).
5. **Mask:** e1temp = `fvc::average(ε)` = average(linearInterpolate(ε)) (AVG:107-113; linearInterpolate unfused, surfaceSum(magSf·ε_f)/surfaceSum(magSf) with boundary faces ε_f = ε_b). mask = (e1temp ≤ 0.95) ? 0.0 : ε (UP:76-86). **Boundary values stay 0.**
6. **gh** = mask·(g & C): exact (zero components of g); no −ghRef; gh_b = +0 (UP:91).
7. **ghf** = interpolate(mask)·(g & Cf): internal fma(w, mask_P − mask_N, mask_N)·RN(9.81·Cf_y); **boundary 0** (UP:92).

---

## 5. updateHeatSource (HS:278-354), every step

### 5.1 Built once (HS:123-238)

- Unique coordinates: sort; keep a value if `values[i] − last ≥ 1e-7`; EB gives 45, 45, 180.
- Columns: lower_bound(v − 1e-7), accepted if |found − v| < 1e-7; column `zi·nx + xi`; sorted by C_y ascending. Matched by gpuFV's column CSR.
- yDim = max − min of the cell points' y; xcoord = C_x, zcoord = C_z.

### 5.2 Every step

1. t = the **new** time after `runTime++` (HS:280); use Time's exact value (uniform/time).
2. sourceTerm = 0 (HS:284).
3. Per column, ascending y (from the atmosphere at y = 0 into the plate), the first cell with **α1 > 0.05 (strict)**, α^{n+1} (HS:291-308).
4. Parallel only: column minimum across processors (HS:312-316).
5. sourceTerm[c] = beamIntensity(x, C_y, z, t)/yDim if yDim > 1e-12 (HS:319-339).
6. **beamIntensity** (HS:241-275): t ≤ tshift, so focnow = 0.0165, Qnow = 700; w = 0.00018·sqrt(1.0 + sqr((y − 0.0165)/0.2)); xc = 0; zc = 0.04166666·t + 0.001; I = ((2.0·700)/(sqr(w)·π))·exp(−2.0·(sqr((x − xc)/w) + sqr((z − zc)/w))). No FMA (Q15). exp: H51.
7. Write time only: BeamProfile for every cell (HS:344-353).

---

## 6. momentumPredictor (MP:34-100)

Differences from VMP:33-69 and Phase 5 §2.5:

1. **DC** = (1e6·((1.0 − m)·(1.0 − m)))/((m·(m·m)) + 1e-12), m = epsilon1mask (MP:39-41; pow3(s) = s·sqr(s), SC:246-249). Solid 1e18, gas 0.
2. magGradAlpha = mag(gradAlpha1); nHatM = gradAlpha1/(magGradAlpha + δN), per component (MP:44-45). δN is beamWeldFoam's member (BW:343).
3. **Marangoni** = ((−4.5e-4·(gradT − (nHatM·(nHatM & gradT))))·magGradAlpha) (MP:47-48); gradT is the **previous step's** (zero from t = 0).
4. damper skipped (MP:50-54).
5. **pVap** = (((clamp((T − 3535)/50)·0.54)·1e5)·exp(X)), clamp = min(max(r, 0), 1); X = (LHV·Mm)·((T − 3560)/((R·T)·3560)); T = T^n, internal **and boundary** (MP:57-64).
6. **UEqn** = ((((ddt(ρ,U) + div(rhoPhi,U)) + MRF) + divDevTau(U)) + Sp(DC,U)) − Marangoni·damper == fvModels.source (MP:66-75): diag += V·DC after divDevTau; source += V·M (internal only); divDevTau with **laplacian Gauss linear corrected** (H60).
7. **`UEqn.relax()`**: "UFinal" matches ".*" → **0.99** (FM:578-750): D += cmptMax|iC|; D = max(|D|, sumOff); **D /= 0.99**; D −= cmptMin(iC); S += (D − D0)·U.
8. momentumPredictor false: no solve (MP:82-99).

---

## 7. thermophysicalPredictor (TP:35-312)

finalIteration is true throughout (inferred), so every solve and relax uses **`TemperatureFinal`** (".*" 0.99).

### 7.1 Before the loop

1. TRHS = 0 (TP:45).
2. **rhoCp** = ρ·cp, a fresh temporary: its `oldTime()` is a copy of the current value, so **rhoCp₀ ≡ rhoCp^{n+1}** (H46).
3. **rhophicp** = interpolate(cp)·rhoPhi (linear fused, then a product), named `(interpolate(cp)*rhoPhi)` → **upwind** (TP:48).
4. magGradAlpha = mag(gradAlpha1) (TP:50).
5. limitedAlpha1 = min(max(α1, 0), 1); **mu** = ((lα·4500)·2e-6) + (((1 − lα)·0.1)·1.48e-5) (TP:53-61).
6. **Viscous dissipation** (TP:65-73): gradU = grad(U^n); `gradU.T()` is the member T() (new field, no package bug); tau = ((mu·gradU) + (mu·gradU.T())) − ((((2.0/3.0)·mu)·div(phi^n))·I), I spherical (only xx, yy, zz get −s); VD = tau && gradU, a nine-term running sum xx…zz (VectorSpaceI.H:740-752).
7. thermalDamper stays 1.
8. **TEqnConst** = ((((ddt(rhoCp,T) + div(rhophicp,T)) − Sp(ddt(rhoCp) + div(rhophicp), T)) − laplacian(κ,T)) − VD) == sourceTerm (TP:82-91):
   - ddt: diag = ((rΔt·rhoCp)·V); source = (((rΔt·rhoCp)·T^n)·V) (EU:361-395);
   - div: Gauss upwind;
   - fvc::ddt(rhoCp) ≡ +0, so Sp = −V·surfaceIntegrate(rhophicp) on the diagonal (SUP:98-146);
   - laplacian Gauss linear **corrected**, γ_f = interpolate(κ);
   - −VD: source += V·VD; == sourceTerm: source += V·sourceTerm.
9. deltaTm = max(TLiq − TSol, small), small = DBL_EPSILON (never active).
10. **rhoByDeltaT** = ρ/Δt, a **true division** (TP:104).

### 7.2 ε-corrector loop (TP:115-285)

`do { … } while ((iter < 1 || residual > 1e-9) && iter <= 100)`: 1 to 101 iterations, strict comparisons. Iteration k:

1. `iter++`; storePrevIter of ε and T.
2. **TRHS** = L·(fvc::ddt(ρ, ε) + fvc::div(rhoPhi, ε)): ddt = rΔt·((ρ·ε) − (ρ₀·ε₀)); div Gauss **linear**, surfaceIntegrate of rhoPhi·ε_f with ε_f = ε_b on boundaries.
3. evapRamp = (T − 3535)/50.
4. **QvFull** = ((((0.82·LHV)·Mm)·p0)·exp(X))/sqrt(K·T), constants on the host left to right, K = ((2.0·π)·0.446)·8.314.
5. Qv = clamp(evapRamp)·QvFull (max first).
6. **Tcorr** = ((TLiq − TSol)·ε) + TSol.
7. **TEqn** = TEqnConst == ((source(rhoCp,T) − ((Qv·magGradAlpha)·1)) − TRHS): source = s_const − ((0 + V·X1) + V·TRHS); diag, off-diagonals and coefficients copied (H57).
8. **Latent linearisation:** phaseChange = max(pos(1 − ε)·pos(T − TSol), pos(ε)·pos(TLiq − T)), pos(s) = s > 0; lc = ((phaseChange·L)·rhoByDeltaT)/deltaTm; diag += V·lc; source += V·(lc·Tcorr).
9. **Evaporation linearisation:** dQvdT = max((Qv·(((LHV·Mm)/(R·sqr(T))) − (0.5/T))) + (((pos(r)·pos(1 − r))·QvFull)/50), 0); ec = (dQvdT·magGradAlpha)·1; diag += V·ec; source += V·(ec·T), T the current iterate.
10. **`TEqn.relax()`** with 0.99 and the current iterate.
11. `TEqn.solve()` (TemperatureFinal: PBiCGStab DILU 1e-12, relTol 0), T.correctBoundaryConditions().
12. **ε update:** ε = max(min(ε + (((0.95·phaseChange)·(T − Tcorr))/deltaTm), 1), 0) (min first), internal and boundary.
13. **residual** = max(gMax|ε − ε_prevIter|, gMax|min(max((T − TSol)/deltaTm, 0), 1) − ε|).

### 7.3 After the loop

- Log: meanResidual = gSum(|Δε|·V)/gSum(V).
- ddte1 = rΔt·(ε − ε₀) (diagnostic); T.correctBoundaryConditions(); **gradT = grad(T)** (state for the next step).

---

## 8. pressureCorrector (PC:39-152) vs twoPhaseSolver (TPC:41-148)

Identical except:

1. **phig once, before the PISO loop:** phig = (((stf − (ghf·snGrad(ρ·rhok)))·rAUf)·magSf). Equal to the baseline's values (inputs constant, inferred).
2. **stf** = ((interpolate(σK)·snGrad(α1)) + (interpolate(pVap)·snGrad(α1)))·interpolate(damper), σK = 1.5·K; snGrad **corrected**; interpolate(damper) = 1 exactly.
3. **snGrad(ρ·rhok)** of the temporary `(rho*rhok)`, corrected (needs grad((rho*rhok))); ghf_b = 0, so phig_b = stf_b·rAUf_b·magSf_b.
4. **p == p_rgh + ((ρ·gh)·rhok)**, masked gh (PC:129). Output only.
5. Num_divU at write time.

Unchanged from Phase 5: rAU/rAUf, HbyA, phiHbyA with ddtCorr, no adjustPhi, constrainPressure, sourceProxy, `div(phiHbyA) − laplacian(rAUf, p_rgh)` (**corrected**: p_rghEqn.flux() includes the faceFluxCorrection), solver names, p_rgh.relax() no-op, U = HbyA + rAU·reconstruct((phig + flux)/rAUf).

**p_rgh atmosphere: totalPressure**, U's tangentialVelocity branch: K0mKp = (0.5·neg(φ)·magSqr(0)) − (0.5·neg(φ)·magSqr(U_b)); p_b = p0 + ρ_b·K0mKp.

---

## 9. Porting hazards (continuing from H45)

- **H46. rhoCp old time = current value.** ddt source = ((rΔt·rhoCp)·T^n)·V; `fvc::ddt(rhoCp) ≡ +0`. Not a conservative ddt.
- **H47. Relaxation 0.99 everywhere** (TemperatureFinal, UFinal): `D /= 0.99` live; T relax uses the current ε-loop iterate.
- **H48. Restart.** The read epsilon1 is **discarded** (BW:564-569); gradT **must** be read; mask and gh rebuilt; p reset without rhok; ρ₀ per H20. *(Confirmed 2026-10-08.)*
- **H49. Boundary values of calculated fields come from the field algebra** (ε_b, cp_b, κ_b, rhok_b, pVap_b, TSol_b, TLiq_b). **epsilon1mask_b ≡ 0**, so ghf_b = gh_b = 0.
- **H50. Masked buoyancy.** gh, ghf overwritten each step; no −ghRef; p uses gh·rhok in the corrector but gh alone in the constructor.
- **H51. Transcendentals.** exp in pVap (each step), QvFull (each ε iteration), beamIntensity (8,100 per step). sqrt is safe. glibc exp is not correctly rounded and runs its FMA ifunc variant on FMA CPUs (inferred); CUDA exp differs by up to 1 ulp (observed on sourceTerm). Options: port glibc's exp to the device, or compute on the host (Q16).
- **H52. FMA forms in beamWeldFoam's own code.** None (Q15 answered): `v·t + lg`, `1.0 + q·q`, `a·a + b·b`, mag(gradAlpha1), `nHatM & gradT`, `tau && gradU` round every operation. Non-inlined weak template instances may still bind to package (FMA) copies at run time (check with LD_DEBUG=bindings).
- **H53. Unfused field-algebra chains** in the written operand order: cp, κ, rhok, DC, Marangoni, pVap, QvFull, Qv, Tcorr, TRHS, lc, dQvdT, ec, ε update, mu, tau, phig, p. Dimensioned constants are multiplied on the host first.
- **H54. True division vs reciprocal multiplication:** rhoByDeltaT = ρ/Δt but the ddt diagonal uses (1/Δt)·ρ; nHatM divides per component; ÷ deltaTm and ÷ 50 are true divisions.
- **H55. Discrete branches amplify round-off:** phaseChange `pos` (> 0), evapRamp `pos`, mask `≤ 0.95`, column hit `> 0.05`, clamp orders (max∘min for ε, min∘max for lα), the ε-loop exit `residual > 1e-9` and `iter ≤ 100`.
- **H56. Frozen over the ε loop:** cp, κ, rhoCp, rhophicp, mu, VD, TEqnConst, deltaTm, rhoByDeltaT, magGradAlpha. Per iteration: TRHS, evapRamp, QvFull, Qv, Tcorr, phaseChange, lc, dQvdT, ec.
- **H57. TEqn composition order:** source = s_const − ((0 + V·X1) + V·TRHS), + V·(lc·Tcorr), + V·(ec·T), then relax; diag = D_const + V·lc + V·ec, then relax.
- **H58. Time levels:** U^n, phi^n (viscous dissipation), rhoPhi from the alpha step, ρ^{n+1}, α^{n+1}, ε^n in cp/κ/rhok, T^n in pVap/Marangoni/rhok, gradT from the previous step; ε₀ = ε^n, T₀ = T^n.
- **H59. Heat source:** hits on α^{n+1}; the new time's exact value; strict `>`; serial only. Bitwise route: device kernel for the hit indices, intensities on the host with glibc, upload.
- **H60. EB_3D_coarse vs damBreak:** laplacian and snGrad **corrected** (p_rgh, divDevTau, T, stf, snGrad(ρ·rhok)); faceFluxCorrection in p_rghEqn.flux(); totalPressure with tangentialVelocity; slip walls; 3-D; GAMG p_rgh 1e-12; relax 0.99.
- **H61. Viscous dissipation tensor algebra:** member `gradU.T()`; X·I spherical; `&&` a nine-term running sum.
- **H62. Host synchronisations:** one per ε iteration (residual); the T solver's; the meanResidual log value.
- **H63. Reductions:** gMax order-free; fvc::average per-cell face order; gAverage(V) sequential on the host; meanResidual sequential (log only).
- **H64. Iterative-solver divergence:** multicolour DILU gives different T iterates; through H55 this can change ε-loop counts and phaseChange flags. Bitwise or 1e-8 agreement in the melting regime needs OpenFOAM's sequential DILU or must accept branch flips.
- **H65. Diagnostics at write time** (nneps1, BeamProfile, Num_divU, ddte1) do not feed back.

---

## 10. Open questions (continuing from Q14)

- **Q15. Answered:** no FMA in libbeamWeldFoam.so (see Status). Remaining: `LD_DEBUG=bindings` for weak instances of `mag`, `&`, `&&` on GeometricField\<vector/tensor\>.
- **Q16.** glibc exp vs CUDA exp on the pVap/Qv argument range (X ≈ −280…0) and the beam's; port glibc's e_exp (FMA variant) if they differ. Oracle: BeamProfile in written directories.
- **Q17. Mostly answered** (see Status). ViscousDissipation, TRHS, Qv, T, ε, gradT, DC, Marangoni and pVap are done on a heating step and a melting step. Remaining: the momentum matrix (UEqn with Sp(DC) and the Marangoni source), and the pressure corrector (phig with rhok, p).
- **Q18. Answered for one melting step:** 6 ε iterations on both. A difference in count stays possible near the 1e-9 exit (the residual here is 4.69e-10).
- **Q19.** Confirm gpuFV's totalPressure takes the tangentialVelocity branch (signed zeros only).
- **Q20.** Confirm the step-1 ε₀ rule (H58) with a dump of `epsilon1_0` or ddte1 at the first write.
- **Q21.** The user's reference run is on 6 ranks (not bitwise against serial); Phase 6 validation needs a serial OpenFOAM reference in the melting regime (user's go-ahead).
- **Q22.** Is `runTime.writeTime()` false during construction (UP:62; HS:344)? Diagnostic only.
