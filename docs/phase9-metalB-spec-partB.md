# Phase 9 porting spec, part B: the metal-B surface terms (PR #4 at f6c23dc), as a delta to the Phase 6 spec

Traced on 2026-10-16 by openfoam-reader (read-only). Each claim is marked **[V]** (VERIFIED: read in the source at the cited `path:line`) or **[U]** (UNVERIFIED: inferred, or not yet checked against the source or binary).

Hazards are numbered HB1… and questions QB1…, so they don't collide with part A's numbers. Renumber them when the two parts are merged.

**Path prefixes**
- `MBF\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\reference\beamWeldFoam-metalB-f6c23dc\applications\solvers\beamWeldFoam\`
- `BWF\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\OpenFOAM\gustavodominoni-13\beamWeldFoam\applications\solvers\beamWeldFoam\` (e5088f4)
- `OF\` = `\\wsl.localhost\Ubuntu-26.04\opt\openfoam13\`
- `CASEB\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\reference\beamWeldFoam-metalB-f6c23dc\tutorials\EB_3D_dissimilar\`
- `GPU\` = `\\wsl.localhost\Ubuntu-26.04\home\gustavodominoni\gpuFV\worktrees\metalB\`

**File keys**

PR #4 (f6c23dc):
- MB = `MBF\metalB.C`
- MP' = `MBF\momentumPredictor.C`
- TP' = `MBF\thermophysicalPredictor.C`
- BWB = `MBF\beamWeldFoamMetalB.C`
- PCB = `MBF\pressureCorrector.C`

Original (e5088f4):
- MP = `BWF\momentumPredictor.C`
- TP = `BWF\thermophysicalPredictor.C`
- BW = `BWF\beamWeldFoam.C`
- PC = `BWF\pressureCorrector.C`

OpenFOAM 13:
- AVG = `OF\src\finiteVolume\finiteVolume\fvc\fvcAverage.C`
- SSI = `OF\src\finiteVolume\finiteVolume\fvc\fvcSurfaceIntegrate.C`
- SIS = `OF\src\finiteVolume\interpolation\surfaceInterpolation\surfaceInterpolationScheme\surfaceInterpolationScheme.C`
- LIN = `OF\src\finiteVolume\interpolation\surfaceInterpolation\schemes\linear\linear.H`
- IP = `OF\src\twoPhaseModels\interfaceProperties\interfaceProperties.C`
- CST = `OF\src\twoPhaseModels\interfaceProperties\surfaceTensionModels\constant\constantSurfaceTension.C`
- GG = `OF\src\finiteVolume\finiteVolume\gradSchemes\gaussGrad\gaussGrad.C`
- ZG / ZGH = `OF\src\finiteVolume\fields\fvPatchFields\basic\zeroGradient\zeroGradientFvPatchField.C` / `.H`
- GFH / GF = `OF\src\OpenFOAM\fields\GeometricFields\GeometricField\GeometricField.H` / `.C`
- DS = `OF\src\OpenFOAM\primitives\Scalar\doubleScalar\doubleScalar.H`
- SC = `OF\src\OpenFOAM\primitives\Scalar\Scalar.H`
- DSH = `OF\src\OpenFOAM\dimensionedTypes\dimensionedScalar\dimensionedScalar.H`

gpuFV:
- EB = `GPU\core\src\EngineBeam.cu`
- OPS = `GPU\core\include\gpufv\Operators.hpp`
- EO = `GPU\core\src\EngineOperators.cpp`
- FI = `GPU\core\src\fv\FvcIntegrate.cu`
- FIP = `GPU\core\src\fv\FvcInterpolate.cu`
- BWM = `GPU\session\beamWeldFoamModule.H`
- IVM = `GPU\session\incompressibleVoFModule.C`
- FMA = `docs\fma-contraction.md`

**Notation**
- Every `·`, `/`, `+`, `−` is one IEEE double operation, rounded on its own. libbeamWeldFoam.so has no FMA (Phase 6 Q15); this is assumed for the renamed build (QB1).
- Parentheses give the evaluation order.
- **host** means a dimensionedScalar operation, done once in double.
- **per element** means each cell and each boundary face: field algebra computes boundary values too (H49).
- `pos(s) = (s > 0) ? 1 : 0` [V SC:167-170]. `sqr(T) = T·T` [V SC:240-243]. `max` and `min` are ternaries [V DS:97-106]. `small` = DBL_EPSILON = 2.220446049250313e-16 [V DS:60-61].

---

## B0. Case settings (EB_3D_dissimilar)

| Item | Value | Status / cite |
|---|---|---|
| Mesh | 1 block, 30×30×120 over 3×3×6 mm (108,000 cells). Patches: lowerWall (wall); atmosphere, rightWall, leftWall, frontAndBack (patch). No constraint patches. | [V] `CASEB\system\blockMeshDict:30-44,54-101`. Patch order in polyMesh/boundary [U] |
| Metal A | ρ1 7900; σ 1.8 (constant model); dsigmadT −4.3e-4; p0 1e5; Tvap 3090; Mm 0.0558; LHV 6.1e6 | [V] `physicalProperties.phase1:27`; `phaseProperties:20-40` |
| Metal B | ρB 7850; Tvap 3134; Mm 0.0558; LHV 6.09e6; σ 1.9; dsigmadT −3.5e-4 | [V] `physicalProperties.metalB:26,57-69` |
| Switches | All on. metalBVapour_ (Tvap and LHV differ, Mm equal), metalBSigma_, metalBdSigmadT_. So cS, grad(cS) and xB are all allocated. Each switch is a value comparison: "metal B = metal A" turns it off. | [V] MB:72-75, 79-94, 96-103, 148-186 |
| Dampers | damperSwitch is absent, so false: damper_ ≡ thermalDamper_ ≡ 1 (zeroGradient) | [V] BWB:129, 509-522; fvSolution:94-119 |
| PIMPLE | momentumPredictor no, so surfaceTensionForce is used only in phig; nOuter 1 | [V] fvSolution:84-92 |
| Linearisations | evaporation and latent both default true | [V] BWB:134-138 |
| Schemes | grad default Gauss linear; interpolation default linear; snGrad default corrected. fvc::average has no scheme entry (linearInterpolate is hard-wired) | [V] fvSchemes:28-31, 61-69; AVG:112 |
| BCs | α1 and αB: zeroGradient, atmosphere inletOutlet 0. T: fixedGradient −100 on lowerWall and atmosphere, zeroGradient elsewhere | [V] `initial/alpha.metalB:21-50`, `initial/alpha.phase1:21-50`, `initial/Temperature:21-50` |
| Hard-coded | R 8.314; TSmooth 50; δN = 1e-8/pow(average(V), 1/3) | [V] BWB:354-363 |

## B1. Call order

1. **Construction.** readMetalB (BWB:581) calls correctMetalBFraction (MB:202) [V].
   - The cS, grad(cS) and xB computed here are never read before step 1 recomputes them: the rest of the constructor uses only metalProperty (BWB:585-612) [U, from the call order].
   - They are not written: IOobject defaults to NO_WRITE (MB:154,168,181) [U].
2. **prePredictor** (BWB:656-679) [V]:
   1. `incompressibleVoF::prePredictor`: the alpha step; K comes from interface.correct (TVS:68-71).
   2. `transportMetalB` (BWB:666). Its last call is correctMetalBFraction (MB:307), made after αB is clipped and `alphaB.correctBoundaryConditions()` runs (MB:304-305). So cS, grad(cS) and xB come from α1^{n+1} and αB^{n+1}.
   3. `correctMetalBDensity` (BWB:667).
   4. `gradAlpha1_ = fvc::grad(alpha1)` (BWB:672).
   5. `updateProperties`, then `updateHeatSource` (BWB:675-678).
3. **momentumPredictor.**
   - Marangoni (MP':43-69) uses this step's cS, grad(cS) and gradAlpha1_, and the previous step's gradT.
   - pVap (MP':79-107) uses T^n and this step's xB [V].
4. **thermophysicalPredictor.** Qv and dQvdT are computed in every ε iteration (TP':127-182, 218-239). xB stays fixed over the loop [V].
5. **pressureCorrector.** `phig = ((surfaceTensionForce() − ghf·snGrad(ρ·rhok))·rAUf)·magSf`, once (PCB:53-59) [V].
6. None of these fields has `oldTime()` called on it [V, by reading MB, MP', TP', BWB].

## B2. correctMetalBFraction (MB:207-271)

### B2.1 Inner average: av1 = fvc::average(f), for f = αB (MB:237) and f = α1 (MB:238) [V]

- **Interpolation.** `average(vf) = average(linearInterpolate(vf))` (AVG:105-113). linearInterpolate (LIN:108-116) uses `mesh.surfaceInterpolation::weights()`, then SIS:305-314, then dotInterpolate with geometricOneField (SIS:215-302):
  - **internal face:** `s_f = (λ_f·(f_P − f_N)) + f_N` (SIS:271). Not fused in OpenFOAM's compiled code (FMA doc row "linearInterpolate") [V doc; binary QB2].
  - **non-coupled boundary face:** `s_b = f_b`, the vol field's patch value (SIS:293-296).
  - **coupled (processor) face:** `(λ·f_c) + ((1 − λ)·f_nbr)` (SIS:284-291).
- **Weighted sum.**
  - `p = magSf·s` is a separate surface field: each product is rounded, boundary faces included (AVG:71).
  - `av1_c = surfaceSum(p)_c / surfaceSum(magSf)_c` (AVG:69-73).
  - surfaceSum (SSI:175-214) starts at 0. For each cell it adds the internal faces in increasing face index, owner then neighbour per face (SSI:194-198), then the boundary faces patch by patch, face by face (SSI:200-211).
- **Boundary.** av1 is created with calculated patches (AVG:52-60; default patch type [V GFH:385-390]). `av1_b = s_b = f_b` (AVG:78-81). `av1.correctBoundaryConditions()` (AVG:83) leaves calculated values unchanged [U]. Processor patches are re-evaluated from neighbour values [U].

### B2.2 Outer average av2 = fvc::average(av1) and T5 [V AVG:116-129, the same path]

- Internal faces: `(λ·(av1_P − av1_N)) + av1_N`.
- Boundary faces: `av1_b`, which is `f_b`.

**T5 answer:**
```
av2_c = ( Σ_internal magSf·((λ·(av1_P − av1_N)) + av1_N)   [face order]
        + Σ_boundary magSf_b·f_b )                          [patch order]
        / Σ magSf
av2_b = f_b
```
- The boundary faces contribute `magSf_b·f_b` to both averages, using the source field's own patch values.
- Here `f_b` is:
  - `f[faceCell]` on the zeroGradient patches;
  - on atmosphere (inletOutlet), 0 on inflow faces and `f[faceCell]` on outflow faces, as last evaluated: αB at MB:305, α1 in the alpha step.
- Parallel runs: processor faces use a different interpolation form and are summed after all internal faces. So a decomposed CPU run is not bitwise equal to a serial one here (HB8).

### B2.3 cS internal values (MB:243-253) [V]

```
cS_c = min( max( av2B_c / max(av2α1_c, small), 0 ), 1 )
```
- Evaluated on the Internal fields only.
- Operation order: `max(den, small)`, then the division, then `max(·, 0)`, then `min(·, 1)`. This is the engine's maxUniform → divide → clamp01.
- cS is never −0: `max(−0, 0)` returns the literal +0 [V DS ternary].

### B2.4 Boundary values

- `cS.correctBoundaryConditions()` (MB:254) [V]. Every patch is zeroGradient (MB:150-159) [V], so `cS_b = cS[faceCell]`, an exact copy [V ZG:96-105].
- On a constraint patch the constraint type would replace zeroGradient [U]. There are none here.

### B2.5 grad(cS) (MB:256-259), only with metalBSigma_ [V]

- Lookup name `grad(metalBSurfaceFraction)`, scheme Gauss linear.
- Face values come from the linear scheme (GG:114), which is fused (FMA doc).
- `owner +=`, `neighbour −=`, `boundary +=`, then `/V` (GG:74-91). These are fused gradf forms (FMA doc).
- Boundary values: `gGrad_b += n·(snGrad − (n & gGrad_b))` (GG:125-150) [V]. snGrad of zeroGradient is 0 (ZGH:135-139) [V].
- This equals gpuFV's `Fvc::grad`. Only the internal values feed Marangoni; the boundary values reach only the written Marangoni.

### B2.6 Mole fraction xB (MB:261-269), only with metalBVapour_ [V]

Per element:
```
mB = (cS·ρB)/MmB                          (MB:265; NOT cS·(ρB/MmB))
xB = mB / ( (((1 − cS)·ρ1)/MmA) + mB )    (MB:267-268)
```
- ρ1 = `mixture.rho1()`; MmA = `Mm_` from phaseProperties.
- `xB_b = xB[faceCell]` bitwise [U: same operands and operations].
- `cS = +0` gives `xB = +0`; `cS = 1` gives `xB = 1` exactly [U, IEEE].

## B3. Marangoni (MP':43-69) [V]

The common part is unchanged [V MP':44-45]:
- `mga = mag(gradAlpha1_)`;
- `n = gradAlpha1_/(mga + δN)`, per component;
- δN is BWB:363, not `small`.

| Switches | Per element, component j |
|---|---|
| neither sigma nor dsigmadT | `M_j = (dsA·(gT_j − (n_j·d)))·mga`, `d = n & gT` (MP':66-68, same as MP:47-48) |
| dsigmadT only | `gs_j = sm·gT_j`; `M_j = (gs_j − (n_j·d))·mga`, `d = n & gs` (MP':52-55, 62) |
| sigma (with or without dsigmadT) | `gs_j = (sm·gT_j) + (dσ·gcS_j)`; then the same projection (MP':52-62) |

- `sm = dsA + (cS·dd)`, with `dd = dsB − dsA` on the host (surfaceMetalProperty, MB:375). Without a dsigmadT entry, `dd = +0` and `sm = dsA` exactly.
- `dσ = σB − σA` on the host (MP':59). `gs += t` is an elementwise in-place add.
- `d = ((n_x·gs_x) + (n_y·gs_y)) + (n_z·gs_z)`: the existing kernel's form; Phase 6 Q15 is still open for it (QB3).
- **The PR projects ∇σ:** `(∇σ − n(n·∇σ))·|∇α|`. This confirms the plan. Its association differs from the single-metal branch even when `sm = dsA`.
- UEqn: `−(M·damper)` with damper ≡ 1 (MP':115), so `source += V·M` on internal values only.
- The weighting uses the surface fraction cS, not metalBFraction.

## B4. Recoil pressure (MP':79-107) [V]

| Switch | Expression |
|---|---|
| off | `pVap = ((clA·0.54)·p0)·exp(XA)` (MP':99-106, same as MP:57-64) |
| metalBVapour_ | `pVap = 0.54·(tA + tB)` (MP':86-95) |

Per element (T = T^n; boundary values use T_b and xB_b), for X ∈ {A, B}:
```
rX  = (T − cX)/TS,     cX  = TvapX − (TS/2.0)  host  (vapourRamp, MB:382): cA = 3065, cB = 3109
clX = min(max(rX, 0), 1)
XX  = LMX·((T − TvapX)/((R·T)·TvapX)),  LMX = LHVX·MmX  host  (MB:394)
vpX = p0·exp(XX)                                               (MB:394)
tA  = ((1 − xB)·clA)·vpA          (MP':89-91)
tB  = (xB·clB)·vpB                (MP':92-94)
```
- 0.54 is applied after the sum, and p0 sits inside vp.
- pVap is not a UEqn source. It enters only the surface-tension force (B5), whose boundary faces use pVap_b. So xB_b matters.

## B5. surfaceTensionForce (BWB:682-709) [V]

| Switch | Expression |
|---|---|
| metalBSigma_ off | `((interpolate(σ·K)·snGrad(α1)) + (interpolate(pVap)·snGrad(α1)))·interpolate(damper)` (BWB:701-708, same as BW:651-655; IP:214-218) |
| metalBSigma_ on | `((interpolate((σ·K)·ratio)·snGrad(α1)) + (interpolate(pVap)·snGrad(α1)))·interpolate(damper)` (BWB:685-700) |

- `ratio = 1 + (cS·r)` per element. `r = (σB/σA) − 1` on the host: a dimensioned division, then `operator−(dimensionedScalar, scalar)` [V DSH:53] (BWB:689-692).
- `σ·K = interface.sigmaK() = sigma()·K_` (IP:207-211), where sigma() is a uniform field of σA (CST:63-67). σ·K is computed as a field first and then multiplied by `ratio`: it is **not** `σ·(K·ratio)`.
- The σ in sigmaK and sigmaA_ (MB:90) both come from phaseProperties `sigma`, so they are the same double [V].
- interpolate:
  - linear, fused: `fma(λ, P − N, N)` (FMA doc);
  - boundary faces take the vol patch values, `(σ·K_b)·(1 + cS_b·r)`.
- snGrad(α1) is corrected (computed twice, same values).
- `interpolate(damper)` is exactly 1, so the final product is exact.
- **Same as the single-metal version:** the pVap term, snGrad, the `+`-then-`×` order and the damper. Only the first interpolate's argument changes.
- With `cS ≡ +0` across a face, `ratio = 1` and the result is bitwise the single-metal form [U, IEEE].

## B6. Thermal terms: one ε iteration (TP':115-239) [V]

Frozen over the loop: xB, mga (TP':48), thermalDamper ≡ 1 (TP':74-78).

Per element (only internal values reach TEqn; boundary values only the written Qv):
```
rA      = (T − cA)/TS                                  (TP':129 → MB:382)
QvFullA = (AA·exp(XA))/sqrt(KA·T)                      (TP':131-134 → MB:408-411)
          AX = ((0.82·LHVX)·MmX)·p0,  KX = ((2.0·π)·MmX)·R   (host)
QvS     = clA·QvFullA                                  (TP':136)
```

**metalBVapour_ off:**
```
Qv     = QvS
tdQvdT = (QvS·((LMA/(R·(T·T))) − (0.5/T))) + (((pos(rA)·pos(1 − rA))·QvFullA)/TS)   (TP':173-182)
```

**metalBVapour_ on** (TP':142-171), with rB and QvFullB from metal B's constants (TP':149-154):
```
QvA = (1 − xB)·QvS            i.e. (1 − xB)·(clA·QvFullA)     (TP':156)
QvB = (xB·clB)·QvFullB        different association from A     (TP':157-160)
Qv  = QvA + QvB                                               (TP':162)
t1  = QvA·((LMA/(R·(T·T))) − (0.5/T))
t2  = ((((1 − xB)·pos(rA))·pos(1 − rA))·QvFullA)/TS
t3  = QvB·((LMB/(R·(T·T))) − (0.5/T))
t4  = (((xB·pos(rB))·pos(1 − rB))·QvFullB)/TS
tdQvdT = ((t1 + t2) + t3) + t4                                 (TP':166-170)
```

**Both:**
- `sink = (Qv·mga)·thermalDamper` (TP':192).
- `dQvdT = max(tdQvdT, 0)` (TP':224-231).
- `ec = (dQvdT·mga)·thermalDamper` (TP':233-236).
- `TEqn += Sp(ec, T) − ec·T` (TP':238).
- The matrix composition is unchanged (Phase 6 H57).

Notes:
- tdQvdT is now computed before Tcorr and TEqn, not after the latent linearisation as in TP:183-195. Nothing it reads changes in between, so the values are the same [V].
- Everything above is recomputed every iteration except xB and mga.
- With `xB = +0`: QvA = QvS, QvB = +0, Qv = QvS, and tdQvdT equals the single-metal form after the max. So the metal-B thermal path is bitwise the single path where xB = 0 [U, IEEE reasoning].

## B7. Cold-cell shortcut ranges [U, IEEE analysis on the trees above]

For each metal X, define `coldX ⇔ coldSkippable(AX, KX, R, TvapX, TSmooth, LMX) ∧ T ≥ 1 ∧ (T − cX) ≤ 0`, using EB:110-124 with **X's own constants**. Here that means T ≤ 3065 K for A and T ≤ 3109 K for B.

When coldX holds:
- **Ramp.** `clX = +0` and `pos(rX) = 0`.
- **pVap.** `tX = (w·(+0))·vpX = +0`, because w ∈ [+0, 1] and vpX is finite and ≥ 0. So exp(XX) can be skipped, using any finite vp (the existing kernel uses 1, EB:764-784). `+0 + t = t` exactly.
- **Qv.** coldA gives QvA = +0; coldB gives QvB = +0. The sum is exact.
- **tdQvdT.** coldA makes t1 = ±0 and t2 = +0, so `t1 + t2 = +0`. coldB makes t3 = ±0 and t4 = +0. The full sum then differs only in the sign of a zero, which `max(·, 0)` removes.
  - Implement it as: `t1 + t2 := +0` if coldA; `t3 := +0` and `t4 := +0` if coldB; keep the addition order.
- **Each metal is tested on its own.** Here coldA implies coldB, but not in general.
- **Optional exact skip by composition.**
  - `xB == +0`: the B terms are +0.
  - `xB == 1`: `1 − xB = +0`, so the A terms are +0.
  - This holds for every T ≥ 1 provided `LMX/(R·TvapX) < 709`, since XX < LMX/(R·TvapX) for T > 0. Here these are ≈ 13.25 (A) and 13.04 (B).
  - Most metal cells away from the joint line have xB ∈ {0, 1}.
- **No skip on the hot side** (rX ≥ 1).

## B8. Single-metal path (no physicalProperties.metalB) vs e5088f4

Without the file, MB:44-47 returns, so all switches are false and metalBFraction_ is invalid. metalProperty then returns a uniform field (MB:363) and metalNu returns `nuModel1().nu()` (MB:431) [V].

| Expression | e5088f4 | f6c23dc | Same? |
|---|---|---|---|
| DC, mga, nHatM | MP:39-45 | MP':39-45 | identical text [V] |
| Marangoni | MP:47-48 | MP':66-68 | same tree [V] |
| damper (damperSwitch only) | MP:53: `2.0·ρ/(ρ1+ρ2)`, sum on the host | MP':74-76: uniform ρ1 field + ρ2, per element | same operations, same bits [U] |
| pVap | MP:57-64 | MP':99-106 | same tree [V] |
| mu | TP:57-61 `(lα·ρ1)·ν1 + …` | TP':55-60 `(lα·U(ρ1))·metalNu()` | same per-element operations [U] |
| thermalDamper (damperSwitch only) | TP:77, denominator on the host | TP':76-77, denominator per element | same operations [U] |
| evapRamp | TP:129-132 | TP':129 → MB:382 | same tree [V] |
| QvFull | TP:134-139 | TP':131-134 → MB:408-411 | same tree; π from TP:37 vs MB:406, the same constant [V] |
| Qv | TP:141 | TP':136 | same [V] |
| dQvdT | TP:183-195 | TP':175-181 + 224-231 | same tree, computed earlier, same inputs [V]; max on a held tmp (elementwise) |
| ec, `TEqn +=` | TP:197-202 | TP':233-238 | same [V] |
| surfaceTensionForce | BW:651-655 | BWB:703-707 | same [V] |
| pressureCorrector | PC:39-152 | PCB:39-152 | same [V] |

**Conclusion:** no association or operand order changes on the single-metal path. Three places replace a dimensioned scalar with a uniform field of the same value (MP':76, TP':55-58, TP':77); they run the same IEEE operations per element [U]. Plan check (a) is the confirmation. The constructor and updateProperties are part A's.

Where the metal-B path differs from the single path when switches are on, so "metal B ≈ A" comparisons should expect round-off rather than identical bits:
- **Marangoni:** always differs.
- **pVap:** always differs. Even with xB = 0, `0.54·(clA·(p0·e))` is not `((clA·0.54)·p0)·e`.
- **Qv and dQvdT:** bitwise equal where xB = +0.
- **surfaceTensionForce:** bitwise equal where cS = +0.

## B9. Mapping onto gpuFV

**1. correctMetalBFraction (session, after the transport).**
- Run `Fvc::averageVol` twice, for αB and for α1.
  - The engine interpolates with the input's boundary values (EO:798-805) and stores them as the result's boundary values (FI:266-277).
  - So the chained call reproduces T5 [U: from the code, check against the dump].
- cS: maxUniform(avg²α1, DBL_EPSILON) → divide → clamp01, then set the boundary to the faceCell values (zeroGradient).
- `Fvc::grad` as "grad(metalBSurfaceFraction)", only with sigma.
- xB:
  - scale(cS, ρB) → **true division** by a uniform MmB field → oneMinus → scale(ρ1) → divide by uniform MmA → add → divide.
  - Scaling by 1/Mm instead is wrong (H54).
- **Construction-time values are dead:** they are recomputed before any use.

**2. BeamMomentumCall** (struct OPS:312-341; kernel EB:636-789).
- New inputs, internal and boundary: `surfaceFraction`, `gradSurfaceFraction`, `moleFraction`.
- New host constants: `dsigmadTDiff` (dsB − dsA), `sigmaDiff` (σB − σA), `TvapLowB`, `TvapB`, `LMB`.
- New flags: `blendedMarangoni` (sigma ∨ dsigmadT), `solutal` (sigma), `metalBVapour`.
- Replace the Marangoni block (EB:745-757) and the pVap block (EB:759-784) under these flags.
- For metal B's cold skip, use `coldSkippable(0, 1, R, TvapB, TSmooth, LMB)`.

**3. BeamThermoCall** (struct OPS:263-296; kernel EB:126-247, launcher EB:408-497).
- New input: `moleFraction`, internal and boundary.
- New constants: `TvapLowB`, `TvapB`, `LMB`, `AB`, `KB`, and a flag `metalBVapour`, with `coldSkipB` computed from B's constants.
- Change the Qv block (EB:148-171), the sink (EB:176-178, now the sum) and the dQvdT block (EB:212-242) as in B6 and B7.
- beamTemperatureMatrix is unchanged.

**4. surfaceTensionForce** (BWM:250-265; base IVM:365-374), under sigma:
- sigmaK = scale(K, σ) (IVM:368-369);
- ratio = add(gpuFV:one, scale(cS, r)); gpuFV:one needs boundary values of 1;
- multiply(sigmaK, ratio), then `Fvc::interpolate`, then multiply by snGrad(alpha1);
- then add the existing pVap part.

**5. Switch combinations.** The code paths are independent per term:

| Term | Paths |
|---|---|
| Marangoni | single / blended / blended + solutal |
| pVap | single / Raoult |
| Qv | single / Raoult |
| surfaceTensionForce | single / blended σ |

Field needs: cS if any switch is on; grad(cS) only with sigma; xB only with vapour (MB:148-186).

**6. Placement.** gpuFV computes Marangoni and pVap in updateProperties (BWM:158-180). That is after correctMetalBFraction, so the inputs match OpenFOAM's momentumPredictor [V].

**7. GPU rounding.** Write every new operation with `__dmul_rn` / `__dadd_rn` / `__dsub_rn` / `__ddiv_rn`, as EB already does (EB:3-5).

## B10. Porting hazards

- **HB1 (T5).** Both averages take `magSf_b·f_b` from αB's and α1's patch values. αB's atmosphere values (inletOutlet, depending on phi) at MB:305 therefore enter cS [V AVG:78-81, SIS:293-296].
- **HB2.** In OpenFOAM, the linearInterpolate inside fvc::average is unfused. gpuFV's unfused branch `w*(vP - vN) + vN` (FIP:90) and its sum `num += m.magSf[f]*s` (FI:258) are plain C++. The release build uses nvcc's default `--fmad`; only GPUFV_ORACLE sets `--fmad=false` (core/CMakeLists.txt:62). So both lines may be contracted to FMA, and cS would be bitwise only in the oracle build [U].
  - Fix: a rounded variant used only for metal B, which keeps the single-metal e1temp unchanged (plan rule 2).
- **HB3.** Association traps:
  - QvA = (1−xB)·(clA·QvFullA), but QvB = (xB·clB)·QvFullB;
  - in pVap, 0.54 comes last and p0 sits inside vp;
  - `sm = dsA + cS·dd`;
  - `ratio = 1 + cS·r`;
  - `(σ·K)·ratio`;
  - `((t1 + t2) + t3) + t4`;
  - mB and the two molar-mass divisions are true divisions.
- **HB4.** `small` is DBL_EPSILON, not 1e-15 (MB:219, 249).
- **HB5.** Boundary values that matter:
  - pVap_b (through interpolate(pVap)), which needs xB_b and T_b;
  - (σK·ratio)_b, which needs cS_b.
  - Marangoni_b, Qv_b and grad(cS)_b are written diagnostics only.
- **HB6.** The number of exp calls doubles in the hot zone: pVap once per step, Qv every ε iteration. Phase 6 H51 (CUDA exp vs glibc) applies to each.
- **HB7.** In-place tmp reuse at `max(tdQvdT, 0)`, `1 + tmp`, `gs +=`, the vector `·mga` and `QvA·(…)`. All are elementwise or componentwise, with no component permutation (unlike the T() trap). Low risk, but they run in whichever binary the template binds to (QB2).
- **HB8.** A decomposed CPU reference is not bitwise against serial near processor faces:
  - the coupled interpolation form differs (SIS:286-291);
  - processor faces are summed after the internal faces (SSI:200-211);
  - AVG:83 re-evaluates the processor values [U].
  - Stage checks need serial dumps (Phase 6 Q21).
- **HB9.** The `&` and mag in the blended Marangoni carry the Phase 6 Q15 residue (1–2 ulp).

## B11. Open questions

- **QB1.** Is libbeamWeldFoamMetalB.so FMA-free? Probe: `objdump -d … | grep -c 'vfmadd\|vfmsub\|vfnmadd'`, expecting 0.
- **QB2.** Which binary runs `fvc::average<double>` and linearInterpolate for MB:237-238: inlined, unfused code in libbeamWeldFoamMetalB.so, or a weak exported copy in libfiniteVolume.so built with FMA?
  - Probes: `nm -DC libfiniteVolume.so | grep 'fvc::average<double>'`; `LD_DEBUG=bindings foamRun -solver beamWeldFoamMetalB`; or compare the dumped metalBSurfaceFraction with host replicas in both forms.
  - The Phase 6 mask never settled this, because it only tests a threshold.
- **QB3.** The `&` and mag forms (Phase 6 Q15, remaining part).
- **QB4.** Confirm the HB2 release-build contraction by comparing release and oracle averageVol output on the dump.
- **QB5.** αB's atmosphere patch values at MB:305 come from part A's transport spec.
- **QB6.** Never checked:
  - the patch order in polyMesh/boundary;
  - that a calculated patch's evaluate leaves its values unchanged (AVG:83);
  - the processor-patch evaluate;
  - the exact line of GeometricField::operator=(tmp) that copies the boundary field (GF:1850-1931 region, grep only).
