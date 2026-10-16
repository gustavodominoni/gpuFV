# Phase 9 metal-B porting spec, part A: bulk terms (PR #4 at f6c23dc)

Traced on 2026-10-16 by openfoam-reader (read-only). This covers the bulk terms only: readMetalB, transportMetalB, correctMetalBFraction (bulk part), correctMetalBDensity, metalProperty/metalNu, the constructor order, and the single-metal bitwise question. The surface terms (metalBSurfaceFraction, gradient, mole fraction, Marangoni, σ ratio, Raoult pVap/Qv, T5) are part B.

**Status markers.** Every claim is marked **[V]** (read in the source and cited) or **[U]** (inferred, or not checked). Hazards are numbered HA1… and questions QA1…, so they do not collide with part B.

The session stopped early (usage limit). Items left unchecked are listed as [U] and under §8.

## Path prefixes and file keys

- `PR\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\reference\beamWeldFoam-metalB-f6c23dc\applications\solvers\beamWeldFoam\`
- `ORIG\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\OpenFOAM\gustavodominoni-13\beamWeldFoam\applications\solvers\beamWeldFoam\` (e5088f4)
- `TUT\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\reference\beamWeldFoam-metalB-f6c23dc\tutorials\EB_3D_dissimilar\`
- `OF\` = `\\wsl.localhost\Ubuntu-26.04\opt\openfoam13\`
- `GPU\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\`

| Key | File |
|---|---|
| BWM / BWMH | `PR\beamWeldFoamMetalB.C` / `.H` |
| MB | `PR\metalB.C` |
| UPB, MPB, TPB, PCB | `PR\updateProperties.C`, `momentumPredictor.C`, `thermophysicalPredictor.C`, `pressureCorrector.C` |
| BW, UP, MP, TP, PC | the same files in `ORIG\` (`beamWeldFoam.C` for BW) |
| FR | `OF\applications\solvers\foamRun\foamRun.C` |
| IV | `OF\applications\modules\incompressibleVoF\incompressibleVoF.C` |
| ITM / ITMH | `OF\applications\modules\incompressibleVoF\incompressibleTwoPhaseVoFMixture\incompressibleTwoPhaseVoFMixture.C` / `.H` |
| IIPT | `OF\applications\modules\incompressibleVoF\incompressibleInterPhaseTransportModel\incompressibleInterPhaseTransportModel.C` |
| TPS, AP | `OF\applications\modules\twoPhaseSolver\twoPhaseSolver.C`, `alphaPredictor.C` |
| VS | `OF\applications\modules\VoFSolver\VoFSolver.C` |
| OTF | `OF\src\OpenFOAM\fields\OldTimeField\OldTimeField.C` |
| GF / GFH / GFR | `OF\src\OpenFOAM\fields\GeometricFields\GeometricField\GeometricField.C` / `GeometricField.H` / `GeometricFieldReuseFunctions.H` |
| SC | `OF\src\OpenFOAM\algorithms\subCycle\subCycle.H` |
| TIME | `OF\src\OpenFOAM\db\Time\Time.C` |
| UPW | `OF\src\finiteVolume\interpolation\surfaceInterpolation\limitedSchemes\upwind\upwind.H` |
| SIS | `OF\src\finiteVolume\interpolation\surfaceInterpolation\surfaceInterpolationScheme\surfaceInterpolationScheme.C` |
| DIV, SI | `OF\src\finiteVolume\finiteVolume\fvc\fvcDiv.C`, `fvcSurfaceIntegrate.C` |
| EU | `OF\src\finiteVolume\finiteVolume\ddtSchemes\EulerDdtScheme\EulerDdtScheme.C` |
| MIX / MIXH | `OF\src\finiteVolume\fields\fvPatchFields\basic\mixed\mixedFvPatchField.C` / `.H` |
| IO | `OF\src\finiteVolume\fields\fvPatchFields\derived\inletOutlet\inletOutletFvPatchField.C` |
| ZG | `OF\src\finiteVolume\fields\fvPatchFields\basic\zeroGradient\zeroGradientFvPatchField.C` |
| FPF | `OF\src\finiteVolume\fields\fvPatchFields\fvPatchField\fvPatchField.C` |
| CVM / CVMH | `OF\src\physicalProperties\viscosityModels\constant\constantViscosityModel.C` / `.H` |
| SCL, DS, INT | `OF\src\OpenFOAM\primitives\Scalar\Scalar.H`, `...\Scalar\doubleScalar\doubleScalar.H`, `...\ints\int\int.H` |
| TPM | `OF\src\twoPhaseModels\twoPhaseMixture\twoPhaseMixture.C` |
| IVM, BWG | `GPU\session\incompressibleVoFModule.C`, `GPU\session\beamWeldFoamModule.H` |
| OPS, EA, FVI, EO, SCH | `GPU\core\include\gpufv\Operators.hpp`, `GPU\core\src\EngineAlgebra.cu`, `GPU\core\src\fv\FvcInterpolate.cu`, `GPU\core\src\EngineOperators.cpp`, `GPU\core\src\fv\Schemes.hpp` |

**Notation.**
- `RN(x)` is x rounded to double.
- `[h]` marks a dimensionedScalar operation, evaluated once on the host.
- Every other operator is one field loop per operation, over internal **and** boundary values, rounded on its own. No FMA in the solver library (Q15, phase 6).
- `ε` = OpenFOAM `small` = **DBL_EPSILON = 2.220446049250313e-16**, not 1e-15 (DS:60-61; `scalar.H`:76) **[V]**.
- `max(a,b)` = `(a > b) ? a : b` and `min(a,b)` = `(a < b) ? a : b` (INT:46-56, used by DS:97-106) **[V]**.
- `pos0(s)` = `s >= 0`, `pos(s)` = `s > 0`, `neg(s)` = `s < 0` (SCL:167-184) **[V]**.

---

## 1. Scope and case

- **Traced:** readMetalB, transportMetalB, correctMetalBFraction (bulk part), correctMetalBDensity, metalProperty, metalNu, every call site in a step and at construction, and the effect on rho, rhoPhi, nu, μ and the updateProperties fields. Serial only.
- **Case: EB_3D_dissimilar** **[V]**.
  - **Mesh** (blockMeshDict:30-44, 54-101): 30×30×120 hexes over 3×3×6 mm, no empty patch. Patch order: lowerWall, atmosphere, rightWall, leftWall, frontAndBack.
  - **fvSolution** (fvSolution:20-34, 84-92, 121-127):
    - alpha: `nAlphaSubCycles 3`, `nAlphaCorr 2`, `MULESCorr yes`, `nLimiterIter 5`;
    - PIMPLE: nOuter 1, nCorrectors 3, momentumPredictor no;
    - relaxation: `".*" 0.99`.
  - **Other settings:** laminar (momentumTransport:17); writeFormat binary (controlDict:36).
  - **alpha.metalB BCs** (`TUT\initial\alpha.metalB`:21-50): zeroGradient on lowerWall, leftWall, rightWall and frontAndBack; **inletOutlet** (inletValue 0, value 0) on the atmosphere. The `defaultFaces empty` entry matches no patch.
  - **Initial fields** (setFieldsDict:18-45): α1 = 1 for y ∈ [1, 3] mm. αB = 1 where also x ≥ 0. Cell centres are at x = ±0.05, ±0.15 … mm, so no centre lies on x = 0.
- **Properties** **[V]**:

| Property | Metal A: physicalProperties.phase1 / phaseProperties | Metal B: physicalProperties.metalB:23-69 | Δ = B − A, [h] |
|---|---|---|---|
| ρ | 7900 | 7850 | −50 |
| ν | 7.6e-7 | 7.6e-7 | |
| cp / cpsolid | 790 / 600 | 820 / 650 | 30 / 50 |
| κ / κsolid | 30 / 25 | 30 / 35 | 0 / 10 |
| Tsolidus / Tliquidus | 1658 / 1723 | 1768 / 1798 | 110 / 75 |
| LatentHeat | 270000 | 270000 | 0 |
| β | 1.8e-5 | 1.4e-5 | RN(1.4e-5 − 1.8e-5) |
| Tvap | 3090 | 3134 | |
| Mm | 0.0558 | 0.0558 | |
| LatentHeatVap | 6.1e6 | 6.09e6 | |
| σ | 1.8 | 1.9 | |
| dσ/dT | −4.3e-4 | −3.5e-4 | |

  Phase 2: ρ 0.1, ν 1.48e-5 (physicalProperties.phase2:19-21).
- **All three switches are ON** in this case (§2.1). Tutorial `Allrun`:21-25 runs `-solver beamWeldFoam`. The reference build is `beamWeldFoamMetalB`.

---

## 2. Construction

### 2.1 readMetalB (MB:33-204) **[V]**

1. **The file.** `typeIOobject<IOdictionary>("physicalProperties.metalB", constant, mesh, MUST_READ, NO_WRITE)`. If `!headerOk()`, the function **returns immediately**: the single-metal path (MB:35-47).
2. **Keys.** Each value goes into `.value()` of a member dimensionedScalar. The dimensions come from the member initialisers (BWM:316-331), so the dictionary values must be plain scalars.

| Key | Member | Default | Dimensions (BWM) | MB line |
|---|---|---|---|---|
| `rho` | rhoB_ | required | dimDensity (316) | 54 |
| `nu` | nuB_ | required | dimKinematicViscosity (317) | 55 |
| `cp` | cpB_ | required | J/kg/K (318) | 56 |
| `cpsolid` | cpBsolid_ | **metal B's `cp`** | (319) | 57 |
| `kappa` | kappaB_ | required | W/m/K (320) | 58 |
| `kappasolid` | kappaBsolid_ | **metal B's `kappa`** | (321) | 59-60 |
| `Tsolidus`, `Tliquidus` | TsolidusB_, TliquidusB_ | required | K (322-323) | 61-62 |
| `LatentHeat` | LatentHeatB_ | required | J/kg (324) | 63 |
| `beta` | betaB_ | required | 1/K (325) | 64 |
| `Tvap` | TvapB_ | metal A's Tvap_ (phaseProperties) | K (326) | 67 |
| `Mm` | MmB_ | metal A's Mm_ | kg/mol (327) | 68 |
| `LatentHeatVap` | LatentHeatVapB_ | metal A's | J/kg (328) | 69-70 |
| `sigma` | sigmaB_ (sigmaA_ from phaseProperties `sigma`) | none; both stay 0 if absent | kg/s² (329-330) | 79-94 |
| `dsigmadT` | dsigmadTB_ | Marangoni_Constant_ (phaseProperties `dsigmadT`) | (1 0 −2 −1 0) (331) | 96-101 |

3. **Switches.** All are exact `!=` comparisons of doubles (MB:72-75, 93, 103).
   - `metalBVapour_` = TvapB ≠ Tvap ∨ MmB ≠ Mm ∨ LHVB ≠ LHV.
   - `metalBSigma_` = sigmaB ≠ sigmaA. Evaluated only if `sigma` is in the metal-B dictionary.
   - `metalBdSigmadT_` = dsigmadTB ≠ dsigmadT.
4. **Fatal error.** `sigma` is present in the metal-B dictionary **and** `mixture.isDict("sigma")`, i.e. phaseProperties gives σ as a sub-dictionary (MB:79-88). Otherwise sigmaA = `mixture.lookup<scalar>("sigma")` (MB:90).
5. **Fields created.** IOobject defaults are NO_READ, NO_WRITE, registered.

| Field | IOobject | Patches / value | MB |
|---|---|---|---|
| `alpha.metalB` | MUST_READ, AUTO_WRITE | from the file; the read constructor (GF:319-351) also tries `alpha.metalB_0` (GF:344) | 115-129 |
| `metalBFraction` | NO_READ, AUTO_WRITE | calculated (GFH:183-188), 0 | 131-146 |
| `metalBSurfaceFraction` | only if any switch is on; NO_WRITE | zeroGradient, 0 | 148-160 |
| `gradMetalBSurfaceFraction` | only if metalBSigma_ | calculated, 0 | 162-173 |
| `metalBMoleFraction` | only if metalBVapour_ | calculated, 0 | 175-186 |
| `alphaPhi.metalB` | NO_WRITE | `alphaPhi1*dimensionedScalar(dimless,0)`: values ±0, alphaPhi1's (calculated) patch types | 188-200 |

6. **End of readMetalB:** `correctMetalBFraction()` (MB:202), then `correctMetalBDensity()` (MB:203).

### 2.2 Where readMetalB runs (BWM:176-613) **[V]**

1. `incompressibleVoF(mesh)` (BWM:178). This constructs, in order:
   - the mixture: `correct()` gives rho = (α1ρ1)+(α2ρ2) and nu (ITM:40-81, 102-121);
   - VoFSolver's `rhoPhi = interpolate(rho)*phi` (VS:128-139);
   - alphaPhi1 (READ_IF_PRESENT, else phi·interpolate(α1)) and alphaPhi2 (TPS:101-122);
   - `p = p_rgh + rho*gh` with the unmasked gh (IV:59-70);
   - fv::correctPhi (IV:105-119).
2. beamWeldFoam members: rhoB_ … = 0 (BWM:316-334); fields cp_ … ; `gradAlpha1_ = grad(alpha1)` (BWM:523-527).
3. Body:
   - `read()` (571); findUniqueCoordinates, buildCellColumns, calcCellGeometry (575-577);
   - **`readMetalB()` (581)**;
   - TSolidus_, TLiquidus_ with metalProperty (585-588);
   - `epsilon1_` = max(min((T − TSol)/(TLiq − TSol), 1), 0) (590-595);
   - `updateProperties()` (597);
   - **`p = p_rgh + rho*buoyancy.gh`** with the metal-B rho and the masked gh (600). The needReference block (602-612) is not taken here.

### 2.3 What the construction-time correction changes

- **[V]** **rho** = E9 (§3.4), with α1 as read, α2 = 1 − α1 (TPM:192-201) and αB as read. **nu** = E14. **rhoPhi** = ((alphaPhi1·ρ1) + (alphaPhi2·ρ2)) + (±0·(−50)). This **replaces** VoFSolver's interpolate(ρ)·phi, because alphaPhiMetalB_ already exists when MB:327 runs.
- **[V]** metalBFraction = E1 of αB and α1 as read. On a restart it is always recomputed (NO_READ).
- **[U]** **Effect on step 1.**
  - rho, nu and rhoPhi are recomputed in step 1's prePredictor before any use: VS:199-248 preSolve uses only phi; FR:124-147.
  - The construction-time values therefore reach only **p** (BWM:600), which is output only here.
  - rho_0 is **not** affected: it is created later (T1).
  - TSolidus, TLiquidus and epsilon1 at construction **are** blended (with the restart consequence of H48 in the phase 6 spec).
  - Confirm with QA5.

---

## 3. One time step (nOuter = 1): call order and expressions

### 3.1 Call order (FR:122-198)

1. `preSolve` (FR:124; VS:199-248), adjustDeltaT (FR:127), `runTime++` (FR:129). No metal-B work. **[V]**
2. `prePredictor` (FR:147) is **BWM:656-679**: **[V]**
   1. `incompressibleVoF::prePredictor` (BWM:660 → IV:131-140):
      - `twoPhaseVoFSolver::prePredictor`. twoPhaseVoFSolver.H declares no prePredictor (grep), so this is **twoPhaseSolver::prePredictor** (TPS:156-160): `alphaPredictor()` (AP:334-383), then `mixture.correct()` (ITM:102-121);
      - then `rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2` (IV:139).
   2. `if (alphaMetalB_.valid())`: **`transportMetalB()`** (BWM:666; MB:274-308; it ends with **`correctMetalBFraction()`**, MB:307), then **`correctMetalBDensity()`** (BWM:667; MB:311-347).
   3. `gradAlpha1_ = fvc::grad(alpha1)` (672); `updateProperties()` (675; uses metalProperty); `updateHeatSource()` (678).
3. `momentumPredictor` (FR:164; MPB): **`fvm::ddt(rho, U)`** at MPB:111 is the first `rho.oldTime()` of step 1 (EU:361-395, rho.oldTime at EU:384). divDevTau uses the mixture `nu` field (IIPT:102-107, 131: laminar with viscosity = mixture; ITMH:127-130 returns `nu_`). **[V]**
4. `thermophysicalPredictor` (FR:169; TPB): μ (TPB:51-60), rhoCp = ρ·cp (45), rhophicp (46), TRHS with `fvc::ddt(rho, ε)` (123-125; EU:173-211 uses rho.oldTime), rhoByDeltaT (104). **[V]**
5. `pressureCorrector` (FR:174; PCB): reads rho (57, 69, 129, 140). **It writes no rho, nu or rhoPhi.** It is unchanged from PC. **[V]**
6. momentumTransportCorrector (FR:181): laminar Stokes, assumed a no-op. **[U]** (Stokes::correct not read)
7. `postSolve` (VS:251-254: `divU.clear()`); `runTime.write()` (FR:193). **[V]**

**Nothing after BWM:667 rewrites rho, nu or rhoPhi in the step** **[V]** for VS, IV, PCB and TPB; [U] for the Stokes model. rho is AUTO_WRITE (ITM:53-65), so the written `rho` includes the metal-B term. nu (ITM:67-78) and rhoPhi (VS:128-139) are not written.

### 3.2 transportMetalB (MB:274-308) **[V]** unless marked

- **E2, fractionOld** (MB:282-294). Per element, internal and boundary:
  - `M = (α1⁰ > ε) ? α1⁰ : ε`, a new tmp;
  - `q = αB⁰ / M`, reusing M;
  - `r = (q > 0) ? q : 0`;
  - `fo = (r < 1) ? r : 1`.

  Here αB⁰ = `alphaB.oldTime()` (T2) and α1⁰ = `alpha1.oldTime()` = α1ⁿ (T2). fractionOld has calculated patches, so its boundary values come from this algebra.
- **E3, upwind face value** (MB:297: `upwind<scalar>(mesh, alphaPhi1).interpolate(fractionOld)`). The call chain is SIS:378-404 → `interpolate(vf, weights)` (SIS:305-314) → dotInterpolate with geometricOneField (SIS:215-302). `corrected()` is false for upwind. No fvSchemes entry is read.
  - Weights: `w_f = pos0(alphaPhi1_f)` (UPW:116-119). **A flux of exactly ±0 gives w = 1.**
  - Internal faces (SIS:271): `fv_f = w*(fo_P − fo_N) + fo_N`.
    - w = 1: `RN(RN(fo_P − fo_N) + fo_N)`. This is **not** always fo_P bitwise.
    - w = 0: `fo_N`.
    - The package compiles this as an fma (fma-contraction.md, row 1). For w ∈ {0, 1} the fused and unfused forms are identical.
  - Non-coupled boundary faces: `fv_b = fo_b` for **any** flux sign (SIS:293-296).
  - Coupled faces (parallel only): `pLambda·fo_P + (1 − pLambda)·fo_Nbr`, pLambda = pos0(alphaPhi1_b) (SIS:284-292).
- **E4** `alphaPhi.metalB = alphaPhi1 · fv` (MB:296-297), internal and boundary, reusing the fv tmp.
- **E5** `d = fvc::div(alphaPhi.metalB)` (DIV:44-56 → SI:126-156):
  - s = 0;
  - for f = 0 … nInternal−1 in face order: `s[own] += F_f; s[nei] −= F_f` (SI:56-60);
  - then each patch in patch order, faces in order: `s[faceCell] += F_b` (SI:62-73);
  - `d = s / V`, a true division (SI:75);
  - boundary values: extrapolatedCalculated (= cell value; SI:147, 153).
- **E6** `αB* = αB⁰ − (Δt · d)` (MB:299-301). The product is formed first, per cell (Δt·d, not (Δt/V)·s).
  - Δt is `runTime.deltaT()` **after** the sub-cycles: the full step Δt, restored exactly (TIME:1112-1120 restores the TimeState).
  - The tmp is reused in place (GFR:38-73: reusable unless debug). Values are unaffected either way.
- **E7, clip** (MB:304), per element internal and boundary:
  - `m = (αB* > 0) ? αB* : 0` (−0 becomes +0);
  - `αB = (m < α1) ? m : α1`, with α1 = α1ⁿ⁺¹.
  - The assignment `alphaB = tmp` (GF:1891-1916) transfers the internal values. Each patch gets its virtual `operator=`:
    - zeroGradient copies (FPF:266-273);
    - inletOutlet blends `vf·0 + (1 − vf)·value` with its last valueFraction (IO:141-152).

    These boundary values are **overwritten** next.
- **BCs** (MB:305): `alphaB.correctBoundaryConditions()` (GF:1478-1485):
  - zeroGradient: boundary = cell value (ZG:95-105);
  - **inletOutlet** (atmosphere):
    - `updateCoeffs` sets `vf = neg(phi_b)` (IO:106-123), with `phi` the **current phi = phiⁿ** (the pressure corrector has not run yet in this step);
    - `evaluate` gives `(vf·0) + ((1 − vf)·(αB_P + 0/Δ))` (MIX:186-205), i.e. **phi_b < 0 → +0, otherwise αB_P**;
    - `updated_` is reset (FPF:217-226).
- **E1, correctMetalBFraction** (MB:307 → MB:214-223), internal and boundary (calculated patch, so boundary values come from the algebra, not from BC evaluation):
  - `M = (α1 > ε) ? α1 : ε`;
  - `q = αB / M`;
  - `f = min(max(q, 0), 1)` with the ternaries above;
  - α1 = α1ⁿ⁺¹ and αB = the new αB, with the boundary values just evaluated.

  The surface part (MB:225-270) is part B.

### 3.3 metalProperty and metalNu **[V]**

- **E15** `metalProperty(a, b)` (MB:350-365):
  - metal B present: `a + (f · [h](b − a))`. The product `f·Δ` is a new field; `a + tmp` reuses it in place. Internal and boundary.
  - single metal: `volScalarField::New(a.name(), mesh, a)` (MB:363). This is a uniform field, internal **and** boundary = a, with calculated patches (GF:973-1004, 215-238 with `boundaryField_ == dt.value()` at 235; GFH:385-390). Unregistered unless controlDict lists the name in cacheTemporaryObjects (GF:983). For ρ1 the name is `"rho"` (ITM:50).
- **E13** `metalNu()` (MB:415-433), metal B present:
  - `c1 = ρ1 · ν1field` per element = RN(ρ1·ν1). ν1field is the uniform "nu.phase1" field of the constant viscosity model, uniform internal and boundary (CVM:60-72; CVMH:85-88). It is returned as a tmp of a const reference, so it is never reused in place.
  - `c2 = RN([h]RN(ρB·νB) − c1)` per element (dimensioned − field).
  - `t3 = f · c2` (in place).
  - `t4 = c1' + t3`, where c1' is a second evaluation of ρ1·ν1field (same values).
  - `mN = t4 / Rm'`, with `Rm' = metalProperty(ρ1, ρB)` evaluated again (bitwise = Rm).

  Single metal: returns `mixture.nuModel1().nu()` (MB:431).
- **E16, updateProperties** (UPB:41-61). In every phase-1 term, `α1·v1` becomes `α1·(v1 + (f·Δv))`. The tmp from metalProperty is reused for the product. Association otherwise as in phase 6 §4:
  - **cp** = ((ε·((α1·(cp1 + f·30)) + (α2·cp2))) + ((1.0 − ε)·((α1·(cp1s + f·50)) + (α2·cp2s)))) (UPB:41-44);
  - **κ** likewise with Δκ = 0 and Δκs = 10 (UPB:46-52);
  - **TSolidus, TLiquidus, LatentHeat, beta** = (α1·(v1 + f·Δv)) + (α2·v2) (UPB:54-61);
  - **rhok** (UPB:64-70) has no metalProperty; it sees the blended beta and TSolidus.
  - With Δ = 0 (κ, LatentHeat here): `v1 + (f·0)` = v1 exactly (f·0 = ±0).
- **E17, constructor** TSolidus and TLiquidus (BWM:585-588) are the same form, with f from readMetalB.

  **Not read** (they are not in the case): damper (MPB:74-76) and thermalDamper (TPB:76-77), both damperSwitch only.

### 3.4 correctMetalBDensity (MB:311-347) **[V]**

- ρ1 and ρ2 are `mixture.rho1()` and `mixture.rho2()` (MB:313-314).
- rho and nu are written through `mesh.lookupObjectRef<volScalarField>("rho" / "nu")` (MB:321-322). These are the mixture's `rho_` and `nu_` (ITM:53-78). Both have calculated patches, so the assignment is a plain copy, internal and boundary.
- **E9** `rho = ((α1·ρ1) + (α2·ρ2)) + (αB · [h](ρB − ρ1))` (MB:324). The first two terms are bitwise ITM:104's.
- **E10** `rhoPhi = ((alphaPhi1·ρ1) + (alphaPhi2·ρ2)) + (alphaPhi.metalB · [h](ρB − ρ1))` (MB:327-332). The first two terms are bitwise IV:139's. Internal and boundary.
- **E11** `lα = min(max(α1, 0), 1)` (MB:336-339). **E12** `Rm = metalProperty(ρ1, ρB) = ρ1 + (f·(−50))` (MB:340).
- **E14** (MB:342-346):
  - `num = ((lα·Rm)·mN) + (((1 − lα)·ρ2)·ν2field)`;
  - `den = (lα·Rm) + ((1 − lα)·ρ2)`;
  - `nu = num/den`.

  `scalar(1) − lα` is `1 − lα` per element. Products are left to right as written. Internal and boundary.

---

## 4. Answers to T1–T4 and T6

**T1: rho's old time** **[V]** except where marked.
- **Step 1, fresh start or restart.**
  - No `rho.oldTime()` is called at construction. Read: VS, IV, ITM, BWM, MB. [U] for code not read; this case has no fvModels.
  - `mixture.correct()`'s `rho_ = …` (ITM:104) and MB:324 call `storeOldTimes()` (GF:1374-1381 → OTF:256-272). With no old field this stores nothing and only sets the time index.
  - The first `rho.oldTime()` is `fvm::ddt(rho, U)` at MPB:111 (EU:384). OTF:320-349 creates `rho_0` as a **copy of the current rho, after correctMetalBDensity**.
  - So **ρ₀ = metal-B-corrected ρⁿ⁺¹**. TRHS's `fvc::ddt(rho, ε)` (TPB:124) then uses the same ρ₀.
- **Step ≥ 2.** The first write in the step is ITM:104's assignment. `storeOldTimes` copies ρ₀ = ρ at the end of the previous step (OTF:55), which is the previous correctMetalBDensity output.
- **Restart.** `rho_0` is never written: created NO_WRITE (OTF:342-343), and writeOpt is promoted only with an old-old field (OTF:60-63). Restarts therefore follow the step-1 rule.
- **rhoPhi** has no old-time use (Euler; no `oldTime` in VoFSolver, grep). Not relevant.
- **gpuFV impact:** IVM:986-990 copies `rho0 = rho` right after correctMixture in step 1. With metal B this copy must come **after** correctMetalBDensity. IVM:976-979 (steps ≥ 2, at step start) is already correct.

**T2: old alpha.metalB** **[V]** for the creation and storage rules; **[U]** for the patch-copy argument.
- **Step 1.** The first `alphaB.oldTime()` is MB:288. readMetalB, correctMetalBFraction and correctMetalBDensity never call it. OTF:324-349 creates `alpha.metalB_0` as a copy of the current field, i.e. αB at the start of the step:
  - values as read;
  - zeroGradient patches = cell values (ZG:52);
  - inletOutlet patch = the file's `value` (IO:61-66).
- **Step ≥ 2.** MB:288 → `storeOldTimes` copies `alpha.metalB_0` = αB at the end of the previous step (OTF:55). Its boundary values are the ones set by that step's MB:305 evaluation, made with that step's pre-corrector phi.
- **Patch copies.** OTF:55 uses GF:1849-1860 → inletOutlet `operator=` (IO:141-152), which blends with **alpha.metalB_0's own valueFraction**. That valueFraction was copied when the old field was created from αB's, and αB's is 0 at that point: it is set by the dict constructor (IO:74) and αB's BCs are never evaluated before step 1's transport. The blend is therefore `0 + 1·x`, an exact copy, except that −0 becomes +0. **[U]**, see QA2.
- **Never written** (NO_WRITE). On a restart, `readOldTimeIfPresent` (GF:344; OTF:124-156) finds no `alpha.metalB_0`, so restarts follow the step-1 rule. With more outer iterations the same αB⁰ is reused (`hasStoredOldTimes`).
- **α1's old time at MB:289** is α1ⁿ: `~subCycleFields` resets alpha1_0 to the copy taken at SC:166-176 and sets the time indices (SC:183-198).
  - **[U]** Its inletOutlet boundary values are also a plain copy, by the same frozen-valueFraction argument. Nothing evaluates α1's BCs before step 1's first `alpha1.oldTimeRef()`: TPM:192-201 and the constructors read show none.
  - These boundary values were never used in gpuFV before metal B. They now feed fo_b, then alphaPhi.metalB_b, then div.

**T3: alphaPhi1 at MB:297** **[V]**
- It is AP:376's result. talphaPhi1 = 0 (AP:350-358). For k = 1..3: `talphaPhi1 += w·alphaPhi1_k` (AP:373), with
  - w = [h] RN(Δt_sub/Δt);
  - Δt_sub = RN(Δt/3) (TIME:1104).
- Then `alphaPhi1 = talphaPhi1`, internal and boundary (calculated patches). alphaPhi2 = phi − talphaPhi1 (AP:377).
- Each alphaPhi1_k is sub-cycle k's MULES flux:
  - upwind `alpha1Eqn.flux()` (AP:164-165);
  - corrector 0: `+= limited corr` (AP:244);
  - corrector 1: `+= 0.5·limited corr` (AP:249).
- Nothing changes alphaPhi1 between AP:376 and MB:297: ITM:102-121 and IV:139 only read it.
- In gpuFV this is the engine field "alphaPhi1" after IVM:1043, with w computed at IVM:1019 the same way.

**T4: how the clip breaks conservation** (reasoned from E2–E7) **[U]**
- **Where it acts.** `max(·, 0)` adds metal B wherever αB* < 0. `min(·, α1)` removes it wherever αB* > α1ⁿ⁺¹.
- **When αB* leaves [0, α1].**
  - Mathematically, α1 − αB* = (1 − f_c)(α1⁰ − Δt/V·Σ_out F) + Δt/V·Σ_in |F|(1 − f_nbr), and αB* = f_c(α1⁰ − Δt/V·Σ_out F) + Δt/V·Σ_in |F| f_nbr. Both can go negative only when a cell's **outflow over the whole step exceeds its start-of-step metal**, α1⁰·V/Δt.
  - That is possible here because alphaPhi1 is the sum over 3 MULES sub-cycles, in which a cell can be refilled and emptied again within the step.
- **Other sources.**
  - f_c is clamped: αB⁰ > α1⁰ by round-off, or α1⁰ < ε, makes αB⁰ ≠ f_c·α1⁰.
  - Round-off at αB ≈ 0 and αB ≈ α1.
  - Legitimate loss through atmosphere faces: alphaPhi1_b·fo_b.

**T6: the μ of the energy equation** **[V]**
- TPB:51-60 builds its own `mu = ((lα·Rm)·mN) + (((1 − lα)·ρ2)·ν2field)`. It is used only in τ (TPB:64-72), hence in ViscousDissipation.
- It is **neither ρ·ν nor the mixture ν**. It has the same tree and inputs as E14's `num`: α1 is unchanged since the alpha step, and f is unchanged since MB:307. So **μ ≡ num bitwise**.
- The mixture ν enters momentum only, through divDevTau's (ρ·ν) (IIPT:131).
- κ in the laplacian is the blended κ (E16). Single metal: μ ≡ gpuFV's current "nu.num" (BWG:552-555).

---

## 5. The single-metal path: is it bitwise equal to e5088f4?

**Conclusion: yes, bitwise identical** **[V]** for operands and association; **[U]** for the binary (QA8).
- No expression changes its association or operand order.
- The differences are:
  - uniform-field operands in place of dimensionedScalars: same per-element values, including boundary values (GF:235);
  - different tmp reuse (scalars only, in place);
  - one evaluation moved earlier, with unchanged inputs.

| Expression | PR | e5088f4 | Note |
|---|---|---|---|
| readMetalB call | BWM:581 | none | returns at MB:44-47 |
| TSolidus, TLiquidus at construction | BWM:585-588 | BW:561-562 | α1·(uniform T1) ≡ α1·T1 |
| prePredictor metal-B block | BWM:664-668 | none | skipped |
| surfaceTensionForce | BWM:701-708 (else branch) | BW:651-655 | same text |
| cp, κ, TSol, TLiq, L, β | UPB:41-61 | UP:39-50 | same trees |
| Marangoni | MPB:66-68 (else branch) | MP:47-48 | same |
| pVap | MPB:99-106 (else branch) | MP:57-64 | same |
| damper (damperSwitch only) | MPB:74-76 | MP:53 | field (ρ1+ρ2) per element = [h](ρ1+ρ2); same |
| μ | TPB:55-60 | TP:57-61 | (lα·uniform ρ1)·ν1 ≡ (lα·ρ1)·ν1 |
| thermalDamper (damperSwitch only) | TPB:76-77 | TP:77 | same values |
| evapRamp | TPB:129 → MB:379-383 | TP:129-132 | same text |
| QvFull | TPB:131-134 → MB:398-412 | TP:134-139 | same text; `pi` moved from TP:37 to MB:406 |
| dQvdT | expression at TPB:173-182, **evaluated before** Tcorr/TEqn; max at 224-231 | TP:183-195, inside max | same tree. Qv_, T_, evapRamp and QvFull are not modified in between; only evapCoeff's internal values are used |

- heatSource.C has the same line count (357) and no metal-B identifiers (grep) **[U]** (not diffed line by line).
- Make/options are identical.
- **Caveat for the plan's sanity check** ("metal B with metal A's properties = the single-metal run"): it is **not** bitwise guaranteed.
  - metalNu = RN(RN(ρ1·ν1)/ρ1), which may differ from ν1 by 1 ulp, and so may ν and μ (QA1).
  - All metalProperty fields are exactly v1 (Δ = 0).
  - The rho and rhoPhi terms add ±0.

---

## 6. gpuFV mapping notes

1. **Constructor** (`beamWeldFoamSolver(Session&)`, BWG:295-409):
   - read `physicalProperties.metalB`, with the existence test and keys, defaults, switches and fatal error of §2.1;
   - set `metalB_`;
   - require `alpha.metalB` (MUST_READ in OpenFOAM).
2. **initialize()** (BWG:416-490), after `incompressibleVoFSolver::initialize()`, which already gives mixture rho and nu and the unmasked p (IVM:768, 814-816, matching IV:69):
   1. E1 (metalBFraction);
   2. E9 (rho), E10 (rhoPhi: unused, may be skipped **[U]**), E14 (nu and "nu.num");
   3. then TSolidus and TLiquidus with metalProperty (replacing `mix` at BWG:471-472);
   4. epsilon1;
   5. updateProperties;
   6. `p = p_rgh + rho*gh` (BWG:483-485, now with the metal-B rho).
3. **prePredictor** (BWG:492-511):
   - in the new-step block (BWG:495-500), add `alpha.metalB_0 ← alpha.metalB`, a copy with boundary values;
   - after `incompressibleVoFSolver::prePredictor()` (BWG:502): transportMetalB, then correctMetalBDensity;
   - **move the step-1 `rho0 ← rho` copy** (IVM:986-990) to after correctMetalBDensity when `metalB_` is on. This is a hook, or an unconditional move: moving a copy changes no value in the single-metal path;
   - then gradAlpha1 and updateProperties.
4. **transportMetalB with existing operations:**

| Expression | Engine operation | Cite |
|---|---|---|
| E2 | `maxUniform(alpha1_0, ε)`, `divide(alpha.metalB_0, ·)`, `clamp01` | EA:205-209, 222-225 |
| E3 | `FvcCall{interpolate, field = fractionOld, flux = "alphaPhi1", scheme = "gpuFV:metalBUpwind"}`, plus an interpolationSchemes entry `upwind` (or `upwind alphaPhi1`), added like the alpha step's entry (IVM:710-717) | FVI:291-314 (weights pos0); FVI:89-90 (`fmaOF(w, P−N, N)`, exact for w ∈ {0,1}); FVI:104 (boundary = vf boundary); SCH:117-124 |
| E4 | `multiply(alphaPhi1, face)` | |
| E5 | `Fvc::div` (surface → vol) | OPS:38 |
| E6 | `scale(div, Δt)`, `subtract(alpha.metalB_0, ·)` | |
| E7 | `maxZero`, then **`minimum(·, alpha1)`**: **already present** | OPS:121; EA:218-221 (Foam ternaries) |
| BCs | assign internal values, then `evaluateBoundaries(alpha.metalB)` (inletOutlet with the current phi, as for alpha1) | |
| E1 | `maxUniform`, `divide`, `clamp01` into metalBFraction (written field) | |

5. **metalProperty** = `scale(metalBFraction, [h]Δ)` + uniform a. There is no "add uniform" operation: use `scale("gpuFV:one", a)`, which is exact, then `add`. `mix()` (BWG:98-110) changes its phase-1 term from `scale(α1, v1)` to `multiply(α1, metalProp)`, for all 8 properties.
6. **metalNu:**
   - c1 = [h]RN(ρ1·ν1);
   - c2 = [h]RN(RN(ρB·νB) − c1). Bitwise equal to OpenFOAM's per-element field values, because ν1 is uniform;
   - mN = `divide(add(scale(f, c2), uniform c1), Rm)`.
7. **correctMetalBDensity:**
   - rho = `add(rho, scale(alpha.metalB, −50))`, reusing correctMixture's "rho". Bitwise equal to recomputing, because α1 and α2 are unchanged.
   - rhoPhi = `add(rhoPhi, scale(alphaPhi.metalB, −50))`.
   - nu: `multiply(limitedAlpha1, Rm)`, `multiply(·, mN)`, then add the existing "(1-la)*rho2*nu2" into **"nu.num"**; den = that product + the existing "(1-la)*rho2"; `divide`.

   TP's `mu = "nu.num"` (BWG:555) stays valid (T6).
8. FP64 throughout. The bulk path has no FMA candidates (each field loop does one operation; the interpolation weights are 0 or 1; surfaceIntegrate only adds).

---

## 7. Porting hazards

- **HA1.** Step-1 and restart ρ₀ is the **metal-B-corrected** ρⁿ⁺¹ (T1). gpuFV's IVM:986-990 is wrong for metal B. **[V]**
- **HA2.** alpha.metalB_0 is a start-of-step copy (internal and boundary). It is never written; restarts behave like step 1. **[V]** for the rule, [U] for exact patch copies (QA2).
- **HA3.** alpha1_0's **boundary** values now matter (fo_b → alphaPhi.metalB_b). In OpenFOAM they pass through inletOutlet blends with a frozen valueFraction, inferred to be 0. Confirm that gpuFV's alpha10_ boundary values are start-of-step copies, including the sub-cycle restore at IVM:1022, 1040. **[U]**
- **HA4.** Upwind face value with flux ≥ 0, **including ±0**: RN(RN(fo_P − fo_N) + fo_N), **not** fo_P. Boundary faces take fo_b whatever the flux sign. **[V]**
- **HA5.** alphaPhi1 is the rounded, sub-cycle-weighted MULES flux, boundary values included (T3). **[V]**
- **HA6.** div order: internal faces in face order (owner +, neighbour −), then patches in patch order, then ÷V; then ×Δt with the full Δt. **[V]**
- **HA7.** Clip and clamps use Foam's ternaries: max(−0, 0) = +0; min returns the second argument on ties; maxUniform(α1, ε) with ε = DBL_EPSILON. **[V]**
- **HA8.** αB's boundary values after transport are the **evaluated** BCs (inletOutlet with phiⁿ: phi_b < 0 → 0, otherwise the cell value), not the clipped boundary values. metalBFraction's boundary values come from the algebra (calculated patch). **[V]**
- **HA9.** The rho, rhoPhi and nu boundary values all include the metal-B terms. They feed the totalPressure ρ_b, snGrad(ρ·rhok), interpolate(ρ·ν), div(rhoPhi, U), rhophicp and TRHS. **[V]** (expressions) / [U] (list of consumers, taken from the phase 5/6 specs)
- **HA10.** metalNu ≠ ν1 bitwise even where f = 0 (QA1). The metal-B nu differs from the single-metal nu in pure-A cells. **[V]** (expression) / [U] (whether it differs for 7900 and 7.6e-7)
- **HA11.** μ ≡ the nu numerator (T6). Keep it under "nu.num". **[V]**
- **HA12.** At construction, rho must be metal-B-corrected before `p = p_rgh + rho*gh`. TSolidus, TLiquidus and epsilon1 at initialisation are blended. **[V]**
- **HA13.** The switches compare doubles exactly. metalProperty(ρ1, ·)'s temporary is named "rho"; it is harmless unless "rho" is in cacheTemporaryObjects. **[V]**
- **HA14.** The only tmp reuse is in-place scalar arithmetic. The bulk path has no tensor `T()` or `dev2` on a reused tmp, so the package's `T()` bug class does not apply here. **[V]**

---

## 8. Open questions

- **QA1.** Is RN(RN(7900·7.6e-7)/7900) == 7.6e-7? This decides whether the "metal B = metal A" sanity run can be bitwise. Settle with a one-line host computation.
- **QA2.** Are alpha.metalB_0's and alpha.phase1_0's atmosphere boundary values exact copies (frozen inletOutlet valueFraction = 0)? Settle by dumping them from the reference (GPUFV_METALB_DUMP) or printing `valueFraction()` once.
- **QA3.** Is the engine's surface `Fvc::div` per-cell summation order OpenFOAM's face order? div(phi) was bitwise in phase 6 through ViscousDissipation, so probably yes. Add a stage check on `div(alphaPhi.metalB)`.
- **QA4.** How does the engine parse an `upwind` interpolationSchemes entry when `FvcCall.flux` is given (SCH:117-124 `fluxGiven`)? Confirm which entry form to add.
- **QA5.** Confirm that the construction-time rhoPhi, rho and nu reach nothing in step 1 except p, i.e. that nothing reads them before BWM:660. Compare a step-1 dump with and without the constructor correction, or rely on the reference.
- **QA6.** `typeIOobject<IOdictionary>::headerOk()` also checks the file's class (`dictionary`). This was not read; it is an edge case for user files.
- **QA7.** The laminar Stokes `correct()` and `predict()` were assumed to be no-ops (§3.1 item 6). Not read.
- **QA8.** Binary check: the renamed reference must match the installed beamWeldFoam bit for bit on EB_3D_coarse (plan §1 check (a)). The source analysis in §5 predicts that it will.
- **Not covered (part B):** the surface fraction (MB:225-270, T5), surfaceMetalProperty, the metal-B Marangoni, surfaceTensionForce with σ ratio, and Raoult pVap/Qv (MPB:47-63, 80-96; TPB:142-172).
