# Phase 5 porting spec: the alpha predictor (OpenFOAM 13, EB_3D_coarse)

Traced from the sources on 2026-10-07 by a read-only source-reading agent
(openfoam-reader), for the case's own settings. Spot-checked against the
sources: `alphaPredictor.C:373`, `MULESlimiter.C:138-150`, no `relax()` on
the alpha path. The package's compiled code can differ from these sources
(see docs/status.md, Phase 4: `T()`); open question Q5 covers that.

Path prefixes: `OF\` = `/opt/openfoam13/`,
`CASE\` = the beamWeldFoam tutorial `EB_3D_coarse/`,
`BWF\` = `beamWeldFoam/applications/solvers/beamWeldFoam/`,
`GPU\` = this repository.

Files: AP = `OF\applications\modules\twoPhaseSolver\alphaPredictor.C`,
LIM = `OF\src\finiteVolume\fvMatrices\solvers\MULES\MULESlimiter.C`,
CM = `OF\src\finiteVolume\fvMatrices\solvers\MULES\CMULESTemplates.C`,
IC = `OF\src\twoPhaseModels\interfaceCompression\interfaceCompression\interfaceCompression.C`,
IP = `OF\src\twoPhaseModels\interfaceProperties\interfaceProperties.C`.

## Summary

The alpha step is OpenFOAM's `twoPhaseSolver::alphaPredictor`/`alphaSolve`,
unmodified by beamWeldFoam. Per time step it runs 3 sub-cycles. Each
sub-cycle does one implicit upwind solve (symGS, `alpha.phase1Final`), then
2 MULES corrections, the second ½-relaxed. The `".*" 0.99` relaxation never
applies.

The main risks to bitwise agreement:
- **Sub-cycle Δt arithmetic:** `1.0/(Δt/3)` and the flux weight `(Δt/3)/Δt` (§2.2, H1).
- **Linear solver:** OpenFOAM's sequential cell-order symGS, which gpuFV's multicolour symGS does not reproduce (H8).
- **MULES limiter quirks:** own cell excluded from the local bounds, the inletOutlet value included, the outlet test on 2·HO−LO (§2.6, H5).
- **FMA forms not yet in fma-contraction.md** (Q1–Q4).

## 1. Scope and case settings

**What was traced:** one call of `beamWeldFoam::prePredictor` up to the end of the alpha step:
- the alpha predictor;
- what is updated right after it: `mixture.correct()` and `rhoPhi`.

Momentum, energy and pressure are out of scope.

**Settings from the case files:**
- **Solver:** `solver beamWeldFoam` (`CASE\system\controlDict:18`); adjustable Δt, maxCo 0.2, maxAlphaCo 0.1 (`:48-53`).
- **Alpha controls** (`CASE\system\fvSolution:20-34`, entry `"alpha.phase1.*"`):

  | Key | Value |
  |---|---|
  | nAlphaCorr | 2 |
  | nAlphaSubCycles | 3 |
  | MULESCorr | yes |
  | nLimiterIter | 5 |
  | solver | smoothSolver |
  | smoother | symGaussSeidel |
  | tolerance | 1e-12 |
  | relTol | 0 |

  Not given, so defaults apply: maxIter 1000, minIter 0, nSweeps 1, alphaApplyPrevCorr false, MULES globalBounds/extremaCoeff/boundaryExtremaCoeff/smoothingCoeff 0, MULEStolerance 0.
- **PIMPLE:** nOuterCorrectors 1 (`fvSolution:84-92`).
- **Relaxation:** `".*" 0.99` (`:121-127`). It does not apply to alpha (H17).
- **Schemes** (`CASE\system\fvSchemes`):
  - ddt default Euler (`:18-21`);
  - grad default Gauss linear (`:28-31`);
  - `div(phi,alpha) Gauss interfaceCompression vanLeer 1` (`:36`);
  - interpolation default linear (`:61-64`).
- **No fvModels or fvConstraints**, so `divergent()` is false (`OF\applications\modules\incompressibleVoF\incompressibleVoF.H:123-128`).
- **alpha.phase1 boundary conditions:** atmosphere `inletOutlet` (inletValue 0); lowerWall, rightWall, leftWall, frontAndBack `zeroGradient` (`CASE\initial\alpha.phase1:21-50`).
- **Mesh patch order** (this, not the BC file order, drives every boundary loop; `CASE\constant\polyMesh\boundary:17-50`):

  | Index | Patch | Faces |
  |---|---|---|
  | 0 | lowerWall | 8100 |
  | 1 | atmosphere | 8100 |
  | 2 | rightWall | 8100 |
  | 3 | leftWall | 8100 |
  | 4 | frontAndBack | 4050 |

  nInternalFaces = 1,075,275 (odd).
- **Reference run is serial.** Each step logs 3× {smoothSolver line, volume-fraction line, 2× "MULES: Correcting", volume-fraction line}.

## 2. Specification (execution order)

### 2.1 Call chain

1. `foamRun`:
   - `preSolve()`, `adjustDeltaT`, `runTime++`, `pimple.loop()`;
   - `moveMesh`/`motionCorrector`: no-ops on the static mesh (`OF\applications\modules\VoFSolver\moveMesh.C:58-110`);
   - then `solver.prePredictor()` (`OF\applications\solvers\foamRun\foamRun.C:122-147`).
2. Virtual dispatch:
   - `beamWeldFoam::prePredictor` (`BWF\beamWeldFoam.C:630-645`)
   - → `incompressibleVoF::prePredictor` (`incompressibleVoF.C:131-140`)
   - → `twoPhaseSolver::prePredictor`, which runs `alphaPredictor(); mixture.correct();` (`twoPhaseSolver.C:156-160`).
3. beamWeldFoam overrides nothing on the alpha path. The overrides that do run:
   - `alphaPhi()`: twoPhaseSolver's (AP:35-47);
   - `alphaSuSp`: incompressibleVoF's, which returns at once because `!divergent()` (`alphaSuSp.C:37`);
   - `correctInterface()` → `interface.correct()` (`twoPhaseVoFSolver.C:68-71`).
4. Controls are read at construction (`twoPhaseSolver.C:41-71`) via `solverDict("alpha.phase1")`, which matches the regex entry:
   - nAlphaSubCycles is a Constant Function1;
   - nAlphaCorr, MULESCorr, alphaApplyPrevCorr;
   - MULES controls: no `MULES` sub-dictionary, so nIter = nLimiterIter = 5 and tol = MULEStolerance = 0 (`MULES.C:44-75`).

### 2.2 alphaPredictor: sub-cycle set-up (AP:334-383)

1. `nAlphaSubCycles = ceil(value(alphaCoNum))` = 3 (AP:336).
2. `totalDeltaT = runTime.deltaT()` is the full Δt (AP:340).
3. Accumulator `talphaPhi1` = surface field of zeros, calculated patches (AP:350-358).
4. `subCycle<volScalarField, subCycleFields>({alpha1, alpha2}, 3)` (AP:360-370):
   - **subCycleFields constructor** (`subCycle.H:150-179`): per field, `gf0s_[i] = &oldTimeRef()` stores α^n into `alpha1_0`, and a copy of `alpha.phase1_0_` is saved.
   - **`Time::subCycle(3)`** (`Time.C:1098-1109`): time = t − Δt; timeIndex = (ti−1)·3; `deltaT_ /= 3`, `deltaT0_ /= 3`.
   - **Field time index:** (ti−1)·3+1.
   - **Loop:** `!(++alphaSubCycle).end()` runs sub-cycles 1, 2, 3. Each `++` adds deltaT_ to the time and 1 to the index.
   - **Inside a sub-cycle:** `deltaTValue() = Δt/3`, the double division result.
5. **Old time in each sub-cycle:**
   - Sub-cycle 1: nothing is stored; `alpha1.oldTime()` = α^n.
   - Sub-cycles 2 and 3: the first `storeOldTimes()` of the sub-cycle stores the previous sub-cycle's α into `alpha1_0`. The trigger is the fvMatrix constructor's `boundaryFieldRef()` or `oldTime()` in fvmDdt; the value is the same either way.
6. **After each `alphaSolve(3)`:** `talphaPhi1 += (runTime.deltaT()/totalDeltaT)*alphaPhi1;` (AP:373). c = (Δt/3)/Δt as a double; then a tmp c·alphaPhi1; then `+=` on internal and boundary.
7. **End of the for-statement:** `endSubCycle` restores the TimeState. `~subCycleFields` sets `alpha1_0 = α^n` and `alpha2_0 = α2^n`, and resets the field time indices to the global index, so nothing is re-stored later in the step.
8. **Final assignments:** `alphaPhi1 = talphaPhi1(); alphaPhi2 = phi - talphaPhi1();` (AP:376-377).
   - alpha2 is not recomputed here; it stays the last sub-cycle's `1 − α1`.
   - The incoming alphaPhi1 is never read; AP:165 overwrites it first.

### 2.3 alphaSolve set-up (AP:50-132)

- **ocCoeff:** Euler ddt, so ocCoeff = 0 and cnCoeff = 1.
- **Fluxes:** `phiCN` = reference to `phi`, the previous step's corrected flux, constant through the alpha step.
- **Sources:** `divU`, `Su` and `Sp` stay invalid.

### 2.4 MULESCorr implicit predictor (AP:134-191)

1. **Matrix:** `EulerDdtScheme(mesh).fvmDdt(alpha1) + gaussConvectionScheme(mesh, phi, upwind(mesh, phi)).fvmDiv(phi, alpha1)`.
   - The schemes are hard-wired, not looked up in fvSchemes.
   - Each fvMatrix constructor calls `alpha1.boundaryFieldRef().updateCoeffs()` (`fvMatrix.C:333`). inletOutlet sets `valueFraction = neg(phi_b)`: 1 when φ<0, 0 when φ≥0.
   - **ddt** (`EulerDdtScheme.C:287-319`): `rDeltaT = 1.0/deltaTValue()`; `diag = rDeltaT*V`; `source = (rDeltaT*α0)*V`, left to right, not fused.
   - **div** (`gaussConvectionScheme.C:74-125`):
     - w = `pos0(phi)`;
     - `lower = (-w)*phi`; `upper = lower + phi`;
     - `negSumDiag`: diag starts at 0, then per face in order `D[l] -= lower; D[u] -= upper`;
     - `internalCoeffs = phi_b*valueInternalCoeffs`; `boundaryCoeffs = (-phi_b)*valueBoundaryCoeffs`. zeroGradient gives 1 / 0; mixed gives (1−vf) / 0.
   - **Combine:** `C = ddt; C += div`. The diagonal is (rΔt·V) + convDiag, with convDiag summed separately first.
2. **Solve:** `alpha1Eqn.solve()` (AP:156).
   - Dictionary `alpha.phase1Final`: finalIteration is true on every call, because nOuter=1 and no PISO loop is active. It matches the regex entry.
   - `solveSegregated` (`fvScalarMatrix.C:137-184`):
     - `addBoundaryDiag` (patches 0→4, faces in order);
     - totalSource = source + boundaryCoeffs;
     - smoothSolver;
     - restore the diagonal;
     - `correctBoundaryConditions()`: inletOutlet reuses the vf from step 1, because `updated_` is still true.
   - **smoothSolver** (`smoothSolver.C:77-193`):
     - normFactor = gSum(|Apsi − sumA·avg(ψ)| + |b − sumA·avg(ψ)|) + 1e-20.
     - r0 = gSumMag(b − Apsi)/normFactor. If r0 < 1e-12 there are **0 sweeps** (step 1 is such a case).
     - Otherwise repeat {1 symGS sweep; residual} while (++n < 1000 && r ≥ 1e-12).
   - **symGS sweep** (`symGaussSeidelSmoother.C:66-216`):
     - `b' = b`.
     - Forward, cells 0…N−1: ψ = b'[c]; minus U_f·ψ[u_f] for owner faces (old values); /= D[c]; then `b'[u_f] -= L_f·ψ`.
     - Backward, N−1…0: the same, starting from the forward-modified b′ (not reset).
3. **UD flux:** `alphaPhi1 = alpha1Eqn.flux()`.
   - Internal: `faceH = U·ψ[u] − L·ψ[l]` = φ·α_upwind exactly.
   - Boundary: `(internalCoeffs·ψ_P) − boundaryCoeffs`, which gives φ_b·α_P on walls and outflow faces and ±0 on inflow faces.
4. `alpha2 = 1 − alpha1`. alpha2 has calculated patches, so alpha2_b = 1 − α1_b.
5. `alphaPhi2 = phi − alphaPhi1`.
6. **`correctInterface()` → `calculateK()`** (IP:101-142) produces the nHatf the next corrector uses:
   - gradAlpha = `fvc::grad(alpha1, "nHat")`, Gauss linear;
   - gαf = linear interpolate of gradAlpha;
   - nHatfv = gαf/(|gαf| + δN), with δN = 1e-8/pow(average(V), 1/3);
   - `nHatf_ = nHatfv & Sf`;
   - K = −div(nHatf), not used in the alpha step.

### 2.5 Corrector loop, aCorr = 0, 1 (AP:193-291)

1. **High-order flux** HO = `phi * interfaceCompression.interpolate(alpha1)` (IC:51-91):
   - **nHatf:** looked up from the registry, so it is stale (H3).
   - **Linear value:** vff = w·(αP−αN)+αN; boundary values α_b. The fused/unfused form is open (Q1).
   - **Compression term:** `vfc = ((((1.0·sign(φ))·vff)·(1−vff))·nHatf)/|Sf|`, with sign(0) = +1. vfc is forced to 0 on every non-coupled patch.
   - **vanLeer:**
     - limiter ψ_f = (r+|r|)/(1+|r|);
     - r = 2·(gradcf/gradf) − 1, with gradf = αN−αP and gradcf = d·∇α_P if φ>0, else d·∇α_N;
     - if |gradcf| ≥ 1000·|gradf| then r = 2000·sign(gradcf)·sign(gradf) − 1;
     - ∇α Gauss linear; boundary limiter 1;
     - weights λ = ψ·w + (1−ψ)·pos0(φ); face value λ·(αP−αN)+αN.
   - **Combine and clamp:** αf = vanLeer + vfc, then `maxMin(0,1)` (max first, then min; ternaries). HO_f = φ_f·αf_f.
2. `phiCorr = HO − alphaPhi1`. For aCorr=1, alphaPhi1 already holds corrector 0's correction.
3. `alpha10 = copy of alpha1`, internal and boundary.
4. **MULES** (§2.6) with phiBD = **HO**, ψmax = 1, ψmin = 0.
5. **Flux and relaxation update:**
   - aCorr==0: `alphaPhi1 += phiCorr_limited`;
   - aCorr==1: `alpha1 = 0.5*alpha1 + 0.5*alpha10` and `alphaPhi1 += 0.5*phiCorr_limited`.
6. `alpha2 = 1 − α1`; `alphaPhi2 = φ − alphaPhi1`; `correctInterface()`.
7. **After the loop:** Euler, so the CN flux block is skipped.

### 2.6 MULES::correct (CM, LIM)

1. **Set-up:** `rDeltaT = 1.0/deltaTValue()`. λ = 1 everywhere. SuCorr = (V·rΔt)·α.
2. **Limiter bounds** (LIM:138-248):
   - ψMaxn starts at ψmin = 0 and ψMinn at ψmax = 1. **The cell's own value is not included.**
   - Internal faces in order: neighbour values into both cells' extrema. phiCorr > 0 adds to sumPhip[own] and mSumPhim[nei]; otherwise (including 0) to mSumPhim[own] and sumPhip[nei].
   - Patches 0→4: `fixesValue()` is true for inletOutlet, so the atmosphere includes α_b in the extrema; zeroGradient patches add nothing. Every patch adds to sumPhip or mSumPhim.
   - Global bounds: ψMaxn = min(ψMaxn, 1); ψMinn = max(ψMinn, 0).
   - Convert: ψMaxn = V·(rΔt·ψMaxn) − SuCorr; ψMinn = SuCorr − V·(rΔt·ψMinn). Note the association differs from SuCorr's.
3. **5 limiter passes, no early exit:**
   - From the second pass, recompute sumlPhip/mSumlPhim from q = λ·c (internal faces, then patches).
   - λm = clamp01((sumlPhip + ψMaxn)/(mSumPhim + rootVSmall)); λp = clamp01((mSumlPhim + ψMinn)/(sumPhip + rootVSmall)). The first pass omits the sumlPhip/mSumlPhim term.
   - Faces: λ_f = c>0 ? min(λp[own], λm[nei]) : min(λm[own], λp[nei]).
   - Boundary faces: only if (HO_b + c_b) > small²: λ_b = c_b>0 ? λp : λm. Otherwise λ_b stays 1.
4. `phiCorr *= λ`.
5. **Update:** S = surfaceIntegrate(phiCorr) (internal faces in order, then patches 0→4, then /V). α = ((rΔt·α) − S)/rΔt, a true division. Then `correctBoundaryConditions()`, which re-runs inletOutlet's updateCoeffs.

### 2.7 After the alpha step

- `mixture.correct()`:
  - ρ = α1·4500 + α2·0.1. This stores ρ_0 = ρ^n, except in step 1.
  - ν = (lα·ρ1·ν1 + (1−lα)·ρ2·ν2)/(lα·ρ1 + (1−lα)·ρ2), with lα = clamp01(α1).
- `rhoPhi = alphaPhi1·ρ1 + alphaPhi2·ρ2`.
- beamWeldFoam's `gradAlpha1_ = fvc::grad(alpha1)` equals the last calculateK gradient (inferred), so it could be reused.

## 3. Porting hazards

- **H1. Sub-cycle arithmetic.**
  - rΔt_sub = 1.0/(Δt/3.0), not 3/Δt.
  - Flux weight (Δt/3)/Δt, not 1/3.
  - α′ = (rΔt·α − S)/rΔt.
- **H2. Old-time bookkeeping:** the ddt source is α^n in sub-cycle 1 and the previous sub-cycle's α afterwards; `alpha1_0` is restored to α^n afterwards.
- **H3. Stale nHatf:** compression uses the nHatf from the most recent correctInterface.
- **H4. Correctors:**
  - Only aCorr==1 is ½-relaxed.
  - phiCorr = HO − the current accumulated alphaPhi1.
  - α10 is taken before MULES.
- **H5. MULES quirks:**
  - own cell excluded from the extrema;
  - inletOutlet values included, zeroGradient values not;
  - c==0 goes to the else branches;
  - the outlet test uses 2·HO − alphaPhi1 against small²;
  - non-outlet boundary λ stays 1;
  - exactly 5 passes;
  - the association differences;
  - ternary min/max for signed zeros (CUDA fmin/fmax differ).
- **H6. Per-cell summation order:** internal faces in increasing face index (owner +, neighbour −), then patches 0→4. This applies to the limiter sums, surfaceIntegrate, negSumDiag, the boundary diagonal and source, Amul and the residual.
- **H7. Predictor diagonal:** ((rΔt·V) + convDiag) + Σ boundary internalCoeffs, with convDiag accumulated separately.
- **H8. symGS:** OpenFOAM sweeps sequentially in cell order, and the backward pass reuses the forward-modified b′. gpuFV's multicolour GS cannot be bitwise, and MULES's sign tests and clamps can flip on differences at 1e-12. Options: a sequential sweep, or a hyperplane/wavefront order. On a 7-point blockMesh stencil the wavefront order reproduces cell-order GS exactly, if each cell subtracts its lower contributions in increasing lower-cell order, then its owner faces in face order (inferred). Iteration count, normFactor and the 0-sweep exit must also match.
- **H9. Zero-sweep exit** when r0 < 1e-12 (step 1).
- **H10. FMA forms:**
  - Known:
    - interpolate `fma(λ, P−N, N)`;
    - limited weights `fma(ψ, w, (1−ψ)·pos0)`;
    - NVD `d·∇α` form A;
    - `fma(2, q, −1)` (exact anyway);
    - Amul, residual and Gauss grad fused;
    - faceH and field algebra not fused.
  - Undetermined: Q1–Q4.
- **H11. In-place tmp reuse** (scalar, element-wise, low risk; check against the package given the `T()` precedent):
  - `phi*interp`;
  - `vanLeer + vfc` and `maxMin`;
  - the vfc chain on the `sign(φ)` tmp;
  - limiter → weights;
  - `(-w)*phi`;
  - `phiCorr *= λ`;
  - `0.5*α1 + 0.5*α10`;
  - ψMaxn reassigned from an expression of itself;
  - calculateK's `mag + δN`, division and `&`.
- **H12. Serial vs parallel:** processor patches are coupled (compression applies, coupled limiter branches, explicit interface coupling in symGS). Compare only against serial OpenFOAM.
- **H13. Boundary update order for α:**
  1. fvMatrix constructor `updateCoeffs`.
  2. Post-solve evaluate.
  3. HO and the limiter read α_b.
  4. MULES evaluate (with updateCoeffs).
  5. ½-relaxation assigns α_b through `operator=`; inletOutlet blends, zeroGradient copies.
- **H14.** φ_b = 0 counts as outflow (vf = neg(0) = 0).
- **H15.** At φ = 0 the limiter uses ∇α_N (`φ>0` test) while the weights use the owner side (pos0).
- **H16.** δN: compute pow(average(V), 1/3) on the host with glibc.
- **H17.** No relaxation of the alpha equation.
- **H18.** nInternalFaces is odd: calculateK's vector loops may take the scalar-epilogue form for the last internal face (`docs/fma-contraction.md`).
- **H19.** Step 1 is degenerate (U=0); also validate the first non-trivial steps.

## 4. Open questions

- **Q1.** Is `vff = linear(mesh).interpolate(α)` in `interfaceCompressionNew::interpolate` fused? Settle with `gpuFVOracle -diagnose`, or by disassembling the package's symbol.
- **Q2.** FMA forms of `symGaussSeidelSmoother::smooth` in libOpenFOAM.so.
- **Q3.** In the compiled MULES limiter (libtwoPhaseSolver): is `q = λ·c` unfused? Also check `V·(rΔt·ψMaxn) − SuCorr`.
- **Q4.** Scalar-epilogue form on the last internal face for `mag(surfaceVectorField)` and `&` in calculateK.
- **Q5.** Do the package binaries match the sources for HO, MULES and calculateK? Compare the GPU against foamRun intermediates (alphaPhi1, nHatf, α after each corrector).
- **Q6.** Does the alpha symGS approach maxIter=1000 in the melting regime? Check a dumped melting-regime step.
