# beamWeldFoam: two-metal model, code description

Oct 16, 2026 · @Gustavo

## Scope and source revision

This document describes the optional second-metal model of the beamWeldFoam solver, the code that lets two plates of different metals be welded with each metal keeping its own properties. It describes the code only; no other part of the solver is covered beyond the points where the two-metal code plugs in.

**Source:** repository `gustavodominoni/beamWeldFoam`, branch `claude/simulation-speed-improvements-nlsjgc`, commit `f6c23dc` (pull request #4, not yet merged). Line numbers below refer to that commit. The solver is an OpenFOAM-13 solver module derived from `Foam::solvers::incompressibleVoF`.

**Files involved** (all under `applications/solvers/beamWeldFoam/`):

| File | Two-metal content |
| --- | --- |
| `metalB.C` | New file, the core of the model: reading, fractions, transport, density and viscosity correction, property helpers, vapour helpers |
| `beamWeldFoam.H` | New members and helper declarations |
| `beamWeldFoam.C` | Member initialisers, the `readMetalB()` call in the constructor, the hook in `prePredictor()`, the per-metal surface tension in `surfaceTensionForce()` |
| `updateProperties.C` | Blending of the thermal properties |
| `thermophysicalPredictor.C` | Local metal density in the viscous heating and thermal damper; per-metal evaporative cooling and its linearisation |
| `momentumPredictor.C` | Local metal density in the interface damper; per-metal Marangoni force and recoil pressure |
| `Make/files` | Adds `metalB.C` to the build |

**Terminology:**

- **Phase 1** is the metal phase of the two-phase volume-of-fluid (VoF) model, with volume fraction `alpha1` (the field `alpha.phase1`). **Phase 2** is the gas, with `alpha2 = 1 - alpha1`. The VoF transport of `alpha1` is done by the OpenFOAM base solver and is unchanged.
- **Metal A** is the metal of phase 1 as before, with its properties in `constant/physicalProperties.phase1` and its interface properties in `constant/phaseProperties`.
- **Metal B** is the optional second metal. It is not a third VoF phase: phase 1 becomes a mixture of metal A and metal B, and an extra field `alpha.metalB` tracks the volume fraction of metal B.
- **c** (`metalBFraction`) is the fraction of the metal that is metal B, `alpha.metalB / alpha1`, between 0 and 1. **cS** (`metalBSurfaceFraction`) is the version of it used at the interface, and **xB** (`metalBMoleFraction`) its mole fraction. These are defined in the section on metal-B fractions.

## Activation and inputs

The second metal is switched on by the presence of the file `constant/physicalProperties.metalB` and nothing else. `readMetalB()` (`metalB.C:33`) checks for it with a header-only probe, `typeIOobject<IOdictionary>(...).headerOk()` (lines 35–47), and returns at once if the file is missing. In that case no metal-B field is allocated, every `autoPtr` stays empty, and every switch stays `false`.

If the file exists, `readMetalB()` reads it as an `IOdictionary` (line 49) and requires the field file `alpha.metalB` in the start time directory (`IOobject::MUST_READ`, lines 115–129).

### Keys of `physicalProperties.metalB`

All values are SI. Required keys are read with `lookup`, optional ones with `lookupOrDefault` (lines 54–103).

| Key | Member | Units | Required | Default if absent |
| --- | --- | --- | --- | --- |
| `rho` | `rhoB_` | kg/m³ | yes | none |
| `nu` | `nuB_` | m²/s (liquid kinematic viscosity) | yes | none |
| `cp` | `cpB_` | J/(kg·K), liquid | yes | none |
| `cpsolid` | `cpBsolid_` | J/(kg·K), solid | no | `cp` of metal B |
| `kappa` | `kappaB_` | W/(m·K), liquid | yes | none |
| `kappasolid` | `kappaBsolid_` | W/(m·K), solid | no | `kappa` of metal B |
| `Tsolidus` | `TsolidusB_` | K | yes | none |
| `Tliquidus` | `TliquidusB_` | K | yes | none |
| `LatentHeat` | `LatentHeatB_` | J/kg (fusion) | yes | none |
| `beta` | `betaB_` | 1/K (thermal expansion) | yes | none |
| `Tvap` | `TvapB_` | K | no | `Tvap_` of metal A |
| `Mm` | `MmB_` | kg/mol | no | `Mm_` of metal A |
| `LatentHeatVap` | `LatentHeatVapB_` | J/kg (vaporisation) | no | `LatentHeatVap_` of metal A |
| `sigma` | `sigmaB_` | N/m | no | no surface-tension difference |
| `dsigmadT` | `dsigmadTB_` | N/(m·K) | no | `Marangoni_Constant_` of metal A |

Metal A's interface values stay in `constant/phaseProperties`: `sigma`, `dsigmadT` (member `Marangoni_Constant_`), `p0`, `Tvap`, `Mm` and `LatentHeatVap`. `p0` (ambient pressure) is shared by both metals. Two constants used by the vapour terms are fixed in the code: `R_` = 8.314 J/(mol·K) and `TSmooth_` = 50 K.

### The three switches

`readMetalB()` compares metal B's interface values with metal A's and sets three booleans. Each enables one group of two-metal terms, so a term is only evaluated when it can change the result:

| Switch | True when (lines) | Enables |
| --- | --- | --- |
| `metalBVapour_` | `TvapB_`, `MmB_` or `LatentHeatVapB_` differs from metal A's value (72–75) | Raoult recoil pressure and evaporative cooling; allocation of `metalBMoleFraction_` |
| `metalBSigma_` | `sigma` is given and differs from metal A's (79–94) | Blended curvature force, solutal Marangoni term; allocation of `gradMetalBSurfaceFraction_` |
| `metalBdSigmadT_` | `dsigmadTB_` differs from `Marangoni_Constant_` (96–103) | Blended thermal Marangoni coefficient |

The comparisons are exact floating-point `!=` on the values as read. A value equal to metal A's, whether written out or left to its default, leaves the switch `false`.

`sigma` for metal B is only allowed when metal A's `sigma` in `phaseProperties` is a plain constant. If metal A's `sigma` is a sub-dictionary (a non-constant OpenFOAM surface-tension model), the solver stops with a `FatalIOError` (lines 81–88). The reason is that the curvature force is applied by rescaling OpenFOAM's `sigmaK()`, which needs a scalar `sigmaA_` (see the surface-tension section).

### The `alpha.metalB` field

`alpha.metalB` is the volume fraction of metal B in each cell, between 0 and `alpha1`. It is read as a regular `volScalarField` (`MUST_READ`, `AUTO_WRITE`), so it is written at every output time and read back on restart. Its boundary conditions are whatever the case file specifies. In the `EB_3D_dissimilar` tutorial they mirror `alpha.phase1`: `zeroGradient` on the walls and `inletOutlet` with inlet value 0 on the atmosphere patch. Its initial distribution is set with `setFields`, normally a `boxToCell` that sets 1 in the region of plate B, with a default of 0.

## Data model

All two-metal state is held in the solver class, declared in `beamWeldFoam.H:126–200`, between metal A's thermal properties and the shared interface properties. There are three kinds of member: uniform constants, switches, and optional fields held in `autoPtr`s.

**Uniform constants** (`dimensionedScalar`, one value for the whole mesh): `rhoB_`, `nuB_`, `cpB_`, `cpBsolid_`, `kappaB_`, `kappaBsolid_`, `TsolidusB_`, `TliquidusB_`, `LatentHeatB_`, `betaB_`, `TvapB_`, `MmB_`, `LatentHeatVapB_`, `sigmaA_`, `sigmaB_` and `dsigmadTB_`. They are initialised to 0 with their dimensions in the constructor's initialiser list (`beamWeldFoam.C:316–331`), then overwritten in `readMetalB()`. `sigmaA_` is a copy of metal A's `sigma`, read only when metal B gives a `sigma`.

**Switches** (`bool`, initialised `false` at `beamWeldFoam.C:332–334`): `metalBVapour_`, `metalBSigma_` and `metalBdSigmadT_`, described above.

**Fields** (`autoPtr`, empty unless allocated in `readMetalB()`):

| Member | Name on disk | Type | Allocated when | Written | Meaning |
| --- | --- | --- | --- | --- | --- |
| `alphaMetalB_` | `alpha.metalB` | `volScalarField` | metal B present | yes, read on restart | volume fraction of metal B; its old-time value is also used |
| `metalBFraction_` | `metalBFraction` | `volScalarField` | metal B present | yes, not read back | c = `alpha.metalB`/`alpha1`, bounded to \[0, 1\] |
| `alphaPhiMetalB_` | `alphaPhi.metalB` | `surfaceScalarField` (one value per face) | metal B present | no | volumetric flux of metal B, m³/s |
| `metalBSurfaceFraction_` | `metalBSurfaceFraction` | `volScalarField`, `zeroGradient` boundaries | any of the three switches | no | cS, the fraction of metal B extended across the interface |
| `gradMetalBSurfaceFraction_` | `gradMetalBSurfaceFraction` | `volVectorField` | `metalBSigma_` | no | ∇cS, 1/m |
| `metalBMoleFraction_` | `metalBMoleFraction` | `volScalarField` | `metalBVapour_` | no | xB, mole fraction of metal B at the surface |

Whether an `autoPtr` is set is itself used as a test in the code. `alphaMetalB_.valid()` means "metal B present" (`prePredictor()`, `beamWeldFoam.C:664`). `metalBFraction_.valid()` selects the blended or single-metal branch in `metalProperty()` and `metalNu()`. `metalBSurfaceFraction_.valid()`, `gradMetalBSurfaceFraction_.valid()` and `metalBMoleFraction_.valid()` decide which parts of `correctMetalBFraction()` run.

**Memory per cell**, in doubles (excluding OpenFOAM's temporaries):

- Metal B present: 4 (`alpha.metalB` and its old-time copy, `metalBFraction`, and about one more for the face flux `alphaPhi.metalB`, which has roughly three faces per cell, i.e. about 3 doubles per cell in total).
- With `metalBSigma_`: plus 1 for cS and 3 for ∇cS.
- With `metalBVapour_` only: plus 1 for cS and 1 for xB.

**Fields owned by OpenFOAM that the code writes:** the mixture density `rho`, the mixture kinematic viscosity `nu` and the mass flux `rhoPhi`. `rho` and `nu` belong to `incompressibleTwoPhaseVoFMixture` and are fetched from the mesh object registry by name. `rhoPhi` is a public member of the `VoFSolver` base class. See the section on density, viscosity and mass flux.

## Where the code runs in each time step

The two-metal code adds one step to the start of each PIMPLE iteration. Everywhere else it changes how existing terms are evaluated, without adding steps. The solver runs as OpenFOAM's `foamRun`, which calls `prePredictor()`, `momentumPredictor()`, `thermophysicalPredictor()` and `pressureCorrector()` in that order, once per PIMPLE outer iteration. The tutorials use one outer iteration per time step (`nOuterCorrectors 1`).

### Once, in the constructor

`beamWeldFoam.C:581`, after the heat-source geometry is built:

1. `readMetalB()`: read the file and the switches, allocate the fields, then call `correctMetalBFraction()` and `correctMetalBDensity()`, so `rho`, `nu` and the fractions are consistent before the first step.
2. The initial solidus and liquidus fields are built with `metalProperty()` (lines 585–588), and the initial liquid fraction is computed from them.
3. `updateProperties()` (line 597) blends all thermal properties.

### Each PIMPLE iteration

1. **`prePredictor()`** (`beamWeldFoam.C:655`):
   1. `incompressibleVoF::prePredictor()`: OpenFOAM solves `alpha1` (MULES), then sets `rho`, `nu` (in `mixture.correct()`) and `rhoPhi` for a single metal.
   2. If `alphaMetalB_.valid()` (line 664): `transportMetalB()` advances `alpha.metalB` and calls `correctMetalBFraction()`, which updates c, cS, ∇cS and xB. `correctMetalBDensity()` then overwrites `rho`, `nu` and `rhoPhi` with the two-metal values.
   3. `gradAlpha1_ = fvc::grad(alpha1)`.
   4. `updateProperties()` blends `cp`, `kappa`, `TSolidus`, `TLiquidus`, `LatentHeat` and `beta` with `metalProperty()`.
   5. `updateHeatSource()` (no two-metal code).
2. **`momentumPredictor()`**: thermal and solutal Marangoni force, interface damper with the local metal density, Raoult recoil pressure `pVap_`. These are evaluated whether or not the momentum equation is solved (`momentumPredictor no` in the tutorials only skips the solve). If it is solved, `surfaceTensionForce()` is evaluated here as well.
3. **`thermophysicalPredictor()`**: before the loop, the dynamic viscosity for the viscous heating and the thermal damper use the local metal density. Inside the temperature/liquid-fraction corrector loop, each iteration evaluates the per-metal evaporative cooling and its linearisation.
4. **`pressureCorrector()`**: `surfaceTensionForce()`, with the blended curvature force, is evaluated once before the PISO loop (`pressureCorrector.C:56`) and reused by every PISO corrector.

### How often each part runs

| Code | Where | Runs per time step (tutorial settings) |
| --- | --- | --- |
| `readMetalB()` | constructor | once per run |
| `transportMetalB()`, `correctMetalBFraction()`, `correctMetalBDensity()` | `prePredictor()` | once |
| Blended thermal properties (`updateProperties()`) | `prePredictor()` | once |
| Marangoni, damper, recoil pressure | `momentumPredictor()` | once |
| Viscous heating `mu`, thermal damper | `thermophysicalPredictor()`, before the loop | once |
| Per-metal evaporative cooling and its derivative | temperature corrector loop | once per iteration, `minTempCorrector` to `maxTempCorrector` times (about 6 in `EB_3D_dissimilar` during keyholing) |
| Blended curvature force (`surfaceTensionForce()`) | `pressureCorrector()`, before the PISO loop | once (plus once in `momentumPredictor()` if the momentum equation is solved) |

With more than one PIMPLE outer iteration, everything except `readMetalB()` repeats per outer iteration. `transportMetalB()` always starts from the old-time `alpha.metalB` (see the transport section), so repeating it is safe.

## Metal-B fractions: c, cS, ∇cS and xB

`correctMetalBFraction()` (`metalB.C:207–271`) derives every per-cell fraction from `alpha.metalB` and `alpha1`. It is called at the end of `readMetalB()` and of `transportMetalB()`, so once per PIMPLE iteration. There are four fractions because the bulk and the surface need different ones.

### c: fraction of the metal that is metal B (bulk)

Lines 214–223. Computed for every cell whenever metal B is present:

```latex
c = \min\left(\max\left(\frac{\alpha_B}{\max(\alpha_1,\ \varepsilon)},\ 0\right),\ 1\right), \qquad \varepsilon = \texttt{small} = \text{DBL\_EPSILON} \approx 2.2\times 10^{-16}
```

Here α\_B is `alpha.metalB` and α\_1 is `alpha1`. It is a pointwise operation on internal and boundary values alike: the assignment of the expression sets the boundary values from the same ratio of boundary values. c is only meaningful where there is metal. In gas cells it multiplies α\_1 ≈ 0 in every property, so its value there does not matter, but it is kept in \[0, 1\]. c is stored in `metalBFraction_` and drives all bulk properties through `metalProperty()` and `metalNu()`.

### cS: the fraction at the interface

Lines 225–254, only when `metalBSurfaceFraction_` is allocated (any of the three switches). The interface terms (recoil pressure, evaporative cooling, surface tension, Marangoni) act in the interface cells, and about half of those are on the gas side, where α\_1 and α\_B are both near 0. With c, the gas side of the surface above plate B would have c = 0 (or noise) and would behave as metal A. cS extends the composition across the interface instead:

```latex
c_S = \min\left(\max\left(\frac{\overline{\overline{\alpha_B}}}{\max\left(\overline{\overline{\alpha_1}},\ \varepsilon\right)},\ 0\right),\ 1\right)
```

where the double overbar is `fvc::average(fvc::average(·))` (lines 237–238). OpenFOAM's `fvc::average` of a cell field (`src/finiteVolume/finiteVolume/fvc/fvcAverage.C`) does two things:

1. **Interpolate** the cell field to every face, linearly: φ\_f = w\_f φ\_P + (1 − w\_f) φ\_N for an internal face between owner P and neighbour N, with the geometric weight w\_f. On a boundary face it takes the field's boundary value.
2. **Average** the face values of each cell, weighted by face area: φ̄\_P = Σ\_f |S\_f| φ\_f / Σ\_f |S\_f|, over all faces of cell P. The result's boundary values are set to the boundary face values.

One pass reaches one cell into the gas; two passes reach two. That way cS does not jump inside the interface cells, which matters for its gradient (below). Because the ratio is of averages, a gas cell next to pure metal B gets cS ≈ 1, whatever the actual amount of metal it holds.

**Boundary values.** The ratio is assigned to the internal field only (`cS.internalFieldRef() = ...`, line 243). The boundaries are then set by `cS.correctBoundaryConditions()` (line 254), and cS was created with `zeroGradient` patches (line 157), so a boundary value equals the adjacent cell's value. This is deliberate. The ratio of the boundary values of the averages would be 0 on walls where they meet the gas side of the interface above metal B, giving a large false gradient along the wall. Processor patches keep their coupled type, so in parallel they hold the neighbour processor's values after the boundary update.

### ∇cS

Lines 256–259, only when `metalBSigma_`: `gradMetalBSurfaceFraction_() = fvc::grad(cS)`. It uses the case's `gradSchemes` default; in the tutorials that is Gauss linear, i.e. ∇cS\_P = (1/V\_P) Σ\_f S\_f cS\_f, with cS\_f linearly interpolated and boundary faces taking the `zeroGradient` value. It feeds the solutal Marangoni term only.

### xB: mole fraction of metal B at the surface

Lines 261–269, only when `metalBVapour_`. Raoult's law needs mole fractions, so cS (a volume fraction) is converted with each metal's density and molar mass:

```latex
x_B = \frac{c_S\,\rho_B / M_B}{(1 - c_S)\,\rho_A / M_A + c_S\,\rho_B / M_B}
```

Here ρ\_A is `mixture.rho1()`, M\_A is `Mm_` (metal A), ρ\_B is `rhoB_` and M\_B is `MmB_`. In code, the numerator is the temporary `molesB` (line 265). Pointwise, no stencil.

## Transport of alpha.metalB

`transportMetalB()` (`metalB.C:274–308`) advances `alpha.metalB` by one explicit, first-order upwind step, driven by the metal's own VoF flux. It runs after OpenFOAM has solved `alpha1` for the step, so `alphaPhi1` (the metal volume flux through each face over this time step, m³/s) is final.

**Equation.** Metal B is carried by the metal flux in proportion to the fraction of metal B on the upwind side of each face:

```latex
\alpha_B^{n+1} = \alpha_B^{n} - \frac{\Delta t}{V_P} \sum_{f} \phi_{\alpha_1,f}\; c^{\,n}_{\mathrm{up}(f)}
```

Here φ\_{α₁,f} is `alphaPhi1` on face f, V\_P the cell volume, Δt the time step, and cⁿ\_up(f) the old-time fraction c in the upwind cell of face f.

In the code:

1. `fractionOld` (lines 282–294) = min(max(α\_Bⁿ / max(α₁ⁿ, ε), 0), 1) is computed from the **old-time** fields `alphaB.oldTime()` and `alpha1.oldTime()`.
2. The face flux of metal B (lines 296–297): `alphaPhiMetalB_() = alphaPhi1 * upwind<scalar>(mesh, alphaPhi1).interpolate(fractionOld)`. The `upwind` scheme takes, on each face, the value of the cell the flux comes from, using the sign of `alphaPhi1` itself (not of the volume flux `phi`). On boundary faces it takes the boundary value of `fractionOld`. The result is kept in `alphaPhiMetalB_`, because `correctMetalBDensity()` needs it for the mass flux.
3. The update (lines 299–301): `alphaB = alphaB.oldTime() - runTime.deltaT()*fvc::div(alphaPhiMetalB_())`. Here `fvc::div` of a face field is the face-flux sum divided by the cell volume, (1/V\_P) Σ\_f F\_f, with the owner/neighbour sign convention.
4. Clipping (line 304): `alphaB = min(max(alphaB, 0), alpha1)` keeps metal B within the metal, then `alphaB.correctBoundaryConditions()` (line 305).
5. `correctMetalBFraction()` (line 307) recomputes c, cS, ∇cS and xB from the new values.

**Why this form.** Because the face flux of metal B is the metal flux times a fraction in \[0, 1\], metal B moves with exactly the same velocity and interface compression as the metal itself. The metal flux already contains MULES limiting, any sub-cycling (accumulated over the sub-cycles) and the interface-compression flux. With c = 1 everywhere the update reproduces the update of α₁, and metal B cannot travel ahead of the metal. Starting from the old-time value each call means repeated PIMPLE outer iterations do not apply the step twice.

**Properties of the scheme.**

- **Explicit, first-order in space.** The upwind value adds numerical diffusion at composition fronts (the joint, the mixing zone).
- **Conservative before clipping:** the change of total metal-B volume equals the boundary flux. The clipping in step 4 is not conservative, but in practice it changes little. In the `EB_3D_dissimilar` runs to 3 ms the total metal-B volume stayed within 0.003 % of its start value, compared with 0.007 % drift of the total metal volume from the VoF transport itself.
- **Stability** follows from the VoF Courant limit (`maxAlphaCo`) already applied to the time step. No extra time-step limit is added.
- **Old-time storage.** `alphaB.oldTime()` makes OpenFOAM keep the previous time level of `alpha.metalB` automatically. `alpha1.oldTime()` is already kept by the VoF solver.

## Density, viscosity and mass flux correction

`correctMetalBDensity()` (`metalB.C:311–347`) overwrites the three mixture quantities that OpenFOAM computed for a single metal, so each metal keeps its own density everywhere the momentum and pressure equations use them. It runs right after `transportMetalB()` in `prePredictor()`, and once at the end of `readMetalB()`.

**What OpenFOAM computed just before** (`incompressibleTwoPhaseVoFMixture::correct()` and `incompressibleVoF::prePredictor()` in OpenFOAM-13):

```latex
\rho = \alpha_1 \rho_A + \alpha_2 \rho_2, \qquad \rho\phi = \phi_{\alpha_1}\rho_A + \phi_{\alpha_2}\rho_2, \qquad \nu = \frac{\bar\alpha_1 \rho_A \nu_A + (1-\bar\alpha_1)\rho_2\nu_2}{\bar\alpha_1\rho_A + (1-\bar\alpha_1)\rho_2}
```

Here ρ\_A = `mixture.rho1()`, ρ\_2 = `mixture.rho2()`, and ᾱ₁ = min(max(α₁, 0), 1).

### Access to the OpenFOAM fields

The mixture owns `rho` and `nu` as private members and exposes them only as `const` references. Both are registered in the mesh object registry under the names `"rho"` and `"nu"`. The code fetches writable references with `mesh.lookupObjectRef<volScalarField>("rho")` and `("nu")` (lines 321–322). `rhoPhi` is a public, non-const member of the `VoFSolver` base class and is assigned directly. Every later use of `rho`, `nu` and `rhoPhi` in the step (momentum matrix, pressure equation, momentum transport, buoyancy) therefore sees the two-metal values. A GPU port has to own these three fields itself and apply the same correction after its own VoF step.

### Density

Line 324: `rhoMix = alpha1*rho1 + alpha2*rho2 + alphaB*(rhoB_ - rho1)`:

```latex
\rho = \alpha_1\rho_A + \alpha_2\rho_2 + \alpha_B(\rho_B - \rho_A)
```

This equals (α₁ − α\_B)ρ\_A + α\_B ρ\_B + α₂ρ₂, the volume-weighted density of the three materials. Each material is incompressible and the velocity stays divergence-free; metal B only changes how the metal's volume is split. Pointwise, including boundary values.

### Mass flux

Lines 327–332: `rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2 + alphaPhiMetalB_()*(rhoB_ - rho1)`:

```latex
\rho\phi = \phi_{\alpha_1}\rho_A + \phi_{\alpha_2}\rho_2 + \phi_{\alpha_B}(\rho_B - \rho_A)
```

This uses the face flux of metal B from `transportMetalB()`, so the mass carried through each face matches the volume of each material transported. That keeps the momentum equation's `fvm::ddt(rho, U) + fvm::div(rhoPhi, U)` consistent with the density update. Pointwise per face.

In the call from `readMetalB()` the flux of metal B is still 0 (it is created as `alphaPhi1*0`, lines 188–200). The `valid()` test on line 327 only guards against the field not existing.

### Viscosity

Lines 336–346 rebuild `nu` with OpenFOAM's formula, but with the local metal density and viscosity in place of metal A's:

```latex
\nu = \frac{\bar\alpha_1\,\rho_M\,\nu_M + (1-\bar\alpha_1)\,\rho_2\,\nu_2}{\bar\alpha_1\,\rho_M + (1-\bar\alpha_1)\,\rho_2}
```

The two metal quantities are:

- ρ\_M = `metalProperty(rho1, rhoB_)` = ρ\_A + c(ρ\_B − ρ\_A), the local metal density.
- ν\_M = `metalNu()` (lines 415–433), the local metal kinematic viscosity, blended through the dynamic viscosity:

```latex
\nu_M = \frac{\rho_A\nu_A + c\,(\rho_B\nu_B - \rho_A\nu_A)}{\rho_A + c\,(\rho_B - \rho_A)}
```

ν\_A comes from `mixture.nuModel1().nu()`, so metal A may use any OpenFOAM viscosity model, while ν\_B (`nuB_`) is a constant. ν₂ is `mixture.nuModel2().nu()`. The resulting `nu` feeds the momentum transport model (laminar in the tutorials) through the mixture's `nu()`. All pointwise.

## Bulk property blending and the density-dependent terms

Every metal property in the bulk is a linear blend between metal A and metal B by c. The blend is done by one helper, and the existing formulas then mix metal and gas by `alpha1` exactly as before.

### The helper `metalProperty(a, b)`

`metalB.C:350–365`:

```latex
\texttt{metalProperty}(a, b) = a + c\,(b - a)
```

This applies when metal B is present (`metalBFraction_.valid()`). Otherwise the helper returns a uniform field of value a (`volScalarField::New(a.name(), mesh, a)`). a and b are `dimensionedScalar` constants and c is `metalBFraction_`. The result is a temporary `volScalarField` (`tmp`), created on every call.

### Thermal properties, `updateProperties()`

`updateProperties.C:40–61`, once per PIMPLE iteration. Metal A's constant is replaced by `metalProperty(metal A value, metal B value)`:

| Field | Formula | Line |
| --- | --- | --- |
| `cp_` | ε₁ \[α₁ M(cp₁, cp\_B) + α₂ cp₂\] + (1 − ε₁) \[α₁ M(cp₁ˢ, cp\_Bˢ) + α₂ cp₂ˢ\] | 40–43 |
| `kappa_` | same form with `kappa` and `kappasolid` | 45–51 |
| `TSolidus_` | α₁ M(T\_sol,1, T\_sol,B) + α₂ T\_sol,2 | 53–54 |
| `TLiquidus_` | α₁ M(T\_liq,1, T\_liq,B) + α₂ T\_liq,2 | 55–56 |
| `LatentHeat_` | α₁ M(L₁, L\_B) + α₂ L₂ | 57–59 |
| `beta_` | α₁ M(β₁, β\_B) + α₂ β₂ | 61 |

Here M(a, b) is `metalProperty(a, b)`, ε₁ is the liquid fraction `epsilon1_`, superscript s means the solid value, and subscript 2 is the gas. Everything downstream (`rhok_`, the energy equation, the liquid-fraction update, the Darcy damping) uses these fields unchanged. So a cell of metal B melts between metal B's solidus and liquidus, and a mixed cell between the blended values. The same two `metalProperty()` blends of `TSolidus_` and `TLiquidus_` are used once in the constructor (`beamWeldFoam.C:585–588`) to set the initial liquid fraction.

### Terms that used metal A's density

Three existing terms used the constant metal-A density `rho1` (and `cp1_`). They now use the local metal value ρ\_M = `metalProperty(rho1, rhoB_)`:

1. **Viscous heating, dynamic viscosity** (`thermophysicalPredictor.C:51–60`): `rhoMetal` is computed once per call, then `mu = limitedAlpha1*rhoMetal*metalNu() + (1 - limitedAlpha1)*rho2*nu2`, i.e. μ = ᾱ₁ ρ\_M ν\_M + (1 − ᾱ₁) ρ₂ ν₂. It feeds the viscous dissipation τ : ∇U computed just after (lines 62–71).
2. **Thermal damper** (`thermophysicalPredictor.C:73–78`, when `damperSwitch_`): `thermalDamper_ = 2*rhoCp/(rhoMetal*metalProperty(cp1_, cpB_) + rho2*cp2_)`, i.e. 2ρc\_p / (ρ\_M c\_p,M + ρ₂ c\_p,2), with c\_p,M the blended liquid heat capacity. It scales the interface heat sink (evaporative cooling) for the density ratio.
3. **Interface force damper** (`momentumPredictor.C:71–77`, when `damperSwitch_`): `damper_ = 2*rho/(metalProperty(rho1, rhoB_) + rho2)`, i.e. 2ρ / (ρ\_M + ρ₂). It scales the surface-tension, recoil and Marangoni forces at the interface.

All three are pointwise. Without metal B, ρ\_M = ρ\_A and c\_p,M = c\_p,1, and they reduce to the original single-metal expressions.

## Recoil pressure and evaporative cooling

When `metalBVapour_` is true, the recoil pressure and the evaporative cooling are each a sum over the two metals. Each metal contributes its own saturated vapour pressure, weighted by its mole fraction at the surface (Raoult's law), and switches on around its own vaporisation temperature. When it is false, both use the original single-metal expressions, unchanged.

### Shared helpers

All in `metalB.C`, each returning a temporary `volScalarField` for a given metal (T\_v, M, L\_v), with T the temperature field `T_`, p₀ = `p0_`, R = `R_` and ΔT\_s = `TSmooth_` = 50 K:

| Helper | Lines | Expression |
| --- | --- | --- |
| `vapourRamp(Tvap)` | 379–383 | r = (T − (T\_v − ΔT\_s/2)) / ΔT\_s, unclamped; the callers clamp it to \[0, 1\] |
| `vapourPressure(Tvap, Mm, LatentHeatVap)` | 386–395 | p\_sat = p₀ exp(L\_v M (T − T\_v) / (R T T\_v)), Clausius–Clapeyron |
| `evaporativeHeatFlux(Tvap, Mm, LatentHeatVap)` | 398–412 | Q\_full = 0.82 L\_v M p₀ exp(L\_v M (T − T\_v) / (R T T\_v)) / √(2π M R T), Hertz–Knudsen–Langmuir heat flux of the pure metal, W/m² |

The clamped ramp, written Ĉ(r) = min(max(r, 0), 1) below, switches the terms on linearly from T\_v − 25 K to T\_v + 25 K. The factor 0.82 is the evaporation coefficient and 0.54 the recoil fraction of the vapour pressure, both as in the single-metal code.

### Recoil pressure

`momentumPredictor.C:80–97`, once per step:

```latex
p_{vap} = 0.54\left[(1 - x_B)\,\hat r_A\,p_{sat,A} + x_B\,\hat r_B\,p_{sat,B}\right]
```

Here x\_B is `metalBMoleFraction_`, and r̂\_A, p\_sat,A use metal A's (`Tvap_`, `Mm_`, `LatentHeatVap_`), while r̂\_B, p\_sat,B use metal B's (`TvapB_`, `MmB_`, `LatentHeatVapB_`). The single-metal branch (lines 97–106) is 0.54 r̂\_A p\_sat,A, written inline. `pVap_` is applied at the interface in `surfaceTensionForce()` as `fvc::interpolate(pVap_)*fvc::snGrad(alpha1)` (`beamWeldFoam.C:698` and `:706`), multiplied by the interpolated damper.

### Evaporative cooling

`thermophysicalPredictor.C:129–182`, inside the temperature/liquid-fraction corrector loop, so once per iteration:

1. Metal A's terms are always computed first: `evapRamp = vapourRamp(Tvap_)` (line 129), `QvFull = evaporativeHeatFlux(...)` (line 131) and `Qv_ = Ĉ(evapRamp)*QvFull` (line 136).
2. If `metalBVapour_` (lines 142–172): metal B's `evapRampB` and `QvFullB` are computed, then

```latex
Q_{v,A} = (1 - x_B)\,\hat r_A\,Q_{full,A}, \qquad Q_{v,B} = x_B\,\hat r_B\,Q_{full,B}, \qquad Q_v = Q_{v,A} + Q_{v,B}
```

(lines 156–162; `QvA` reuses the `Qv_` from step 1).

3. `Qv_` enters the energy equation as the interface sink `- Qv_*magGradAlpha*thermalDamper_` (line 192). `magGradAlpha` = |∇α₁| turns the surface flux into a volumetric one.

### Linearisation of the evaporative cooling

With `evaporationLinearisation` on (the default), the sink is made implicit about the current temperature: `TEqn += fvm::Sp(evapCoeff, T_) - evapCoeff*T_` (line 238), with `evapCoeff = dQvdT*magGradAlpha*thermalDamper_` (line 233) and `dQvdT = max(tdQvdT, 0)`. The derivative of each metal's term is

```latex
\frac{\partial Q_{v,i}}{\partial T} = Q_{v,i}\left(\frac{L_{v,i} M_i}{R T^2} - \frac{0.5}{T}\right) + x_i\,\mathbf{1}[0 < r_i < 1]\,\frac{Q_{full,i}}{\Delta T_s}
```

with x\_A = 1 − x\_B. The first part is the derivative of the exponential and of the 1/√T factor. The second is the derivative of the ramp, non-zero only inside the switching band (`pos(r)*pos(1 - r)`). Two-metal branch, lines 164–171: `tdQvdT` is the sum of both metals' derivatives. Single-metal branch, lines 173–181: metal A's derivative alone, with x\_A = 1.

All of this is pointwise. The only coupling between cells is through the temperature solve that follows.

## Surface tension and Marangoni force

Two separate surface-tension effects are made metal-dependent. The **curvature (normal) force** uses the blended surface tension. The **Marangoni (tangential) force** uses the blended temperature coefficient and adds a solutal term driven by the gradient of composition along the surface. Both use cS, not c.

### Curvature force

`surfaceTensionForce()` (`beamWeldFoam.C:682–710`). OpenFOAM's interface class provides `interface.sigmaK()` = σ\_A K, where K is the interface curvature, computed and stored privately by `interfaceProperties` from `alpha1`. The single-metal force on each face is `interface.surfaceTensionForce()` = `fvc::interpolate(sigmaK())*fvc::snGrad(alpha1)`. When `metalBSigma_` (lines 685–699), the curvature term is rescaled by the local surface tension instead:

```latex
F_f = \left[\left(\sigma_A K\,\frac{\sigma}{\sigma_A}\right)_f + (p_{vap})_f\right](\nabla\alpha_1)_{\perp f}\;\mathrm{damper}_f, \qquad \frac{\sigma}{\sigma_A} = 1 + c_S\left(\frac{\sigma_B}{\sigma_A} - 1\right)
```

In code: `sigmaRatio = 1 + metalBSurfaceFraction_()*(sigmaB_/sigmaA_ - 1)` (lines 689–692), then `fvc::interpolate(interface.sigmaK()*sigmaRatio)*fvc::snGrad(alpha1)`, plus the recoil term, times `fvc::interpolate(damper_)` (lines 694–699).

- `(·)_f` is linear interpolation to the face.
- `snGrad` is the face-normal gradient.
- The result is a face field (N/m³ times face area later), used in `pressureCorrector.C:56` and, when the momentum equation is solved, in `momentumPredictor.C:134`.

The rescaling is why metal A's `sigma` must be a constant: `sigmaK()` hides K, so σ K is obtained as σ\_A K × (σ/σ\_A). Without `metalBSigma_`, the original single-metal expression is used (lines 700–709).

### Marangoni force

`momentumPredictor.C:43–68`, once per step. Common to both branches:

- `magGradAlpha` = |∇α₁|, from the cached `gradAlpha1_` (`fvc::grad(alpha1)`, computed in `prePredictor()`).
- The interface normal `nHatM` = ∇α₁ / (|∇α₁| + δ\_N), where δ\_N = `deltaN_` is a stabilisation constant scaled with the mean cell size.

The force is the tangential part of the surface-tension gradient, spread over the interface by |∇α₁|:

```latex
\mathbf{F}_M = \left[\nabla\sigma - \hat{\mathbf{n}}(\hat{\mathbf{n}}\cdot\nabla\sigma)\right]|\nabla\alpha_1|
```

When `metalBSigma_ || metalBdSigmadT_` (lines 47–63), the surface-tension gradient is

```latex
\nabla\sigma = \left[\frac{d\sigma}{dT}_A + c_S\left(\frac{d\sigma}{dT}_B - \frac{d\sigma}{dT}_A\right)\right]\nabla T \;+\; (\sigma_B - \sigma_A)\,\nabla c_S
```

- **Thermal part:** `surfaceMetalProperty(Marangoni_Constant_, dsigmadTB_)*gradT_` (line 54). `surfaceMetalProperty(a, b)` = a + cS (b − a) (`metalB.C:368–376`), the counterpart of `metalProperty()` with cS in place of c. `gradT_` is the temperature gradient from the previous temperature solve. This term is the same as before, apart from the blended coefficient.
- **Solutal part**, only when `metalBSigma_` (lines 57–60): `(sigmaB_ - sigmaA_)*gradMetalBSurfaceFraction_()`, i.e. (σ\_B − σ\_A)∇cS. It drives flow along the surface towards the metal of higher surface tension, which is the main mixing mechanism in many dissimilar welds.

The result goes to `Marangoni_` (line 62). Without either switch, the original expression with metal A's `dsigmadT` is used (lines 64–69). `Marangoni_` enters the momentum equation as `- Marangoni_*damper_` (line 115).

**Why cS is double-averaged and has zero-gradient walls.** ∇cS is taken across the interface, where c itself would jump from the metal's value to 0 within one cell. The projection with `nHatM` removes the normal part of that jump only if the normal is exact, which it is not on a curved or deformed surface. A residue would act as a false solutal force on every surface of plate B. Averaging twice moves the jump two cells away from the interface cells. The `zeroGradient` boundaries remove the false gradient that otherwise appears where the surface meets a wall above metal B. What is left is the real solutal force where the composition changes along the surface, near the joint and in the mixing zone, spread over about two cells by the averaging.

## Single-metal paths and operation order

The two-metal code is written so that a case without metal B, or with metal B identical to metal A, runs exactly the floating-point operations of the single-metal solver. A port that wants bit-for-bit agreement with the CPU solver has to keep the same branches and operation order. A port that only needs round-off agreement can ignore the order but must keep the branches' meaning.

### Three levels of activation

| Situation | What runs |
| --- | --- |
| No `physicalProperties.metalB` | No metal-B fields. `metalProperty(a, b)` returns a uniform field a and `metalNu()` returns ν\_A. `prePredictor()` skips transport and density correction. All interface terms take their single-metal branches. |
| Metal B present, no interface values differing from metal A | Transport, fractions c, density, viscosity and mass flux correction, and bulk blending run. cS, ∇cS and xB are not allocated, and the interface terms take their single-metal branches. |
| One or more of the switches true | Only the corresponding interface terms take the two-metal branch. `metalBVapour_`: recoil and evaporative cooling. `metalBdSigmadT_` or `metalBSigma_`: Marangoni. `metalBSigma_` alone: curvature force and solutal term. |

### How the order is kept

- **`metalProperty()` without metal B** returns a uniform field holding the constant, and the calling expressions are unchanged. `alpha1*metalProperty(cp1_, cpB_)` therefore multiplies the same two numbers as `alpha1*cp1_` did.
- **The density-dependent terms** keep the original grouping. For example, μ is computed as `limitedAlpha1*rhoMetal*metalNu()`, which evaluates (ᾱ₁ ρ\_A) ν\_A, the same order as the original `limitedAlpha1*rho1*nu1`. The thermal damper's denominator `rhoMetal*metalProperty(cp1_, cpB_) + rho2*cp2_` adds the same two products per cell as the original scalar `rho1*cp1_ + rho2*cp2_`.
- **The evaporation helpers** `vapourRamp()` and `evaporativeHeatFlux()` reproduce the original inline expressions term by term (same factors, same order), and the single-metal branches of the recoil pressure and the derivative are the original code. The recoil pressure's single-metal branch is still written inline, because its original factor order, ramp × 0.54 × p₀ × exp, differs from that of `vapourPressure()`.
- **The switches** compare metal B's values with metal A's exactly. Equal values, written out or defaulted, keep the single-metal branch.

With metal B identical to metal A in its bulk properties, the blend a + c(b − a) with b = a evaluates to a + c·0 = a exactly. `metalNu()` gives (ρ\_Aν\_A + c·0)/(ρ\_A + c·0) = ρ\_Aν\_A/ρ\_A, which in these cases also came out bit-identical to ν\_A. The two-metal interface branches, by contrast, are not bit-identical to the single-metal ones even for equal values: (1 − x\_B)Q + x\_B Q is not bitwise Q. That is why the switches exist.

## Notes for a GPU port

Almost all of the two-metal model is pointwise arithmetic on cell fields. Only five operations read neighbouring cells, and none needs a global reduction or a linear solve. It adds no equation to solve. The only coupled solves it touches are the existing temperature and pressure solves, through their coefficients.

### Operation types

| Operation | Kind | Where | Neighbours read | Per step |
| --- | --- | --- | --- | --- |
| c, xB, ρ, ν, `metalProperty()` blends, damper, thermal damper, μ | pointwise on cells | fractions, density correction, properties | none | once |
| `rhoPhi` correction | pointwise on faces | `correctMetalBDensity()` | none | once |
| `fractionOld` and upwind face value of it | face stencil (2 cells, choose by flux sign) | `transportMetalB()` | owner or neighbour of each face | once |
| `fvc::div(alphaPhiMetalB_)` | face-to-cell sum | `transportMetalB()` | faces of the cell | once |
| `fvc::average` × 2 for each of α\_B and α₁ | cell → face (linear) → cell (area-weighted mean), twice | `correctMetalBFraction()` | face neighbours, two layers | once |
| `fvc::grad(cS)` (Gauss linear) | cell → face → cell | `correctMetalBFraction()` | face neighbours | once, with `metalBSigma_` |
| Marangoni, recoil pressure | pointwise on cells | `momentumPredictor()` | none (uses cached ∇α₁, ∇T, ∇cS) | once |
| Evaporative cooling and derivative | pointwise on cells | temperature loop | none | once per loop iteration (about 6) |
| Curvature-force ratio, then `fvc::interpolate(sigmaK*ratio)` | pointwise, then face interpolation | `surfaceTensionForce()` | owner and neighbour | once |

### Kernels that fuse well

- **Transport:** one face kernel computing the metal-B face flux (upwind fraction × `alphaPhi1`) and, in the same pass, the mass-flux correction for `rhoPhi`. Then one cell kernel that sums the face fluxes, updates α\_B, clips it to \[0, α₁\], and computes c, ρ and ν.
- **Fractions:** the two double averages share their stencil, so α\_B and α₁ can be averaged together. Then one cell kernel for cS and xB. ∇cS needs cS on the faces, so it is a separate pass.
- **Properties:** the six `metalProperty()` blends in `updateProperties()` plus the three density-dependent terms are independent per cell. The CPU code builds a temporary field for every `metalProperty()` call, about 10 to 12 per step; a fused kernel needs none of them.
- **Temperature loop:** x\_B and all the temperature-independent factors (ρ, M, L\_v, T\_v of each metal) are fixed during the loop. Only the two exponentials, the √T and the ramps depend on T. One kernel per iteration can return both Q\_v and ∂Q\_v/∂T for both metals, which costs two `exp` per cell instead of one.

### Parallel halos (domain decomposition)

On the CPU these exchanges happen inside OpenFOAM's `correctBoundaryConditions()` and the interpolation schemes. A multi-GPU port needs the same five exchanges:

1. **Before the upwind interpolation:** the halo values of `fractionOld`. It is built from the old-time α\_B and α₁, whose halo values are current from the previous step.
2. **After the clipped update:** `alphaB.correctBoundaryConditions()` (line 305).
3. **Between the two `fvc::average` passes:** the first average's result must be exchanged before the second interpolation.
4. **After cS is set:** `cS.correctBoundaryConditions()` (line 254), before ∇cS and before any face interpolation of cS.
5. **After the curvature-force ratio:** for its face interpolation, together with `sigmaK`.

Physical boundaries need no exchange. cS uses `zeroGradient` (boundary = adjacent cell), and the other fields use the case's boundary conditions as given.

### Determinism

`fvc::average`, `fvc::grad` and `fvc::div` are sums over a cell's faces. OpenFOAM accumulates them in a fixed face order. A GPU version that accumulates with atomics will differ by round-off from step to step. Gathering each cell's faces in a fixed order (a cell-to-faces list) keeps results reproducible and allows comparison with the CPU solver at round-off level.

### Measured cost on the CPU

With all interface values of metal B set, the two-metal terms changed the time per step by between −0.5 % and +1.6 % (two measurements, within run-to-run variation), on the 108k-cell `EB_3D_dissimilar` case on 4 cores. Metal B without interface values, and no metal B at all, ran at the same speed as the single-metal solver. The model is small next to the VoF transport and the pressure solve, and is unlikely to be a bottleneck on a GPU either.

## Limitations and approximations

These are properties of the model as written, which a port should reproduce rather than fix unless the physics is meant to change:

- **One mixture phase, not three.** Metal B is a passive composition inside the metal phase. It has no interface of its own with metal A, and no surface tension acts between the two metals.
- **Linear blending.** All bulk properties are blended linearly in the volume fraction c, the viscosity through the dynamic viscosity. Melting is between the blended solidus and liquidus; there is no phase diagram.
- **No diffusion of composition.** Metal B mixes only by advection, plus the numerical diffusion of the first-order upwind scheme.
- **Clipping.** `alphaB = min(max(alphaB, 0), alpha1)` is not conservative. Its effect was small in the tests (0.003 % over 3 ms).
- **Raoult's law** assumes an ideal solution and treats each metal as a single species with average properties (one T\_v, M and L\_v per metal).
- **Constant surface tension for metal A** is required when metal B sets `sigma`, because of the rescaling of `sigmaK()`. Metal B's viscosity is also a constant.
- **Lagged temperature gradient.** The Marangoni force uses `gradT_` from the previous temperature solve, as in the single-metal solver.
- **Smearing at the joint.** The solutal force is spread over about two cells either side of a composition change, by the double average used for cS.
- **Volume versus mole fraction.** The bulk blends use the volume fraction c, the vapour terms the mole fraction x\_B. The surface terms use cS, the bulk terms c, so the composition at the surface and in the bulk can differ by the averaging.

## Appendix: symbols, units and code names

| Symbol | Code name | Units | Meaning |
| --- | --- | --- | --- |
| α₁ | `alpha1` (`alpha.phase1`) | – | metal volume fraction (VoF) |
| α₂ | `alpha2` | – | gas volume fraction, 1 − α₁ |
| α\_B | `alphaMetalB_` (`alpha.metalB`) | – | metal-B volume fraction, 0 ≤ α\_B ≤ α₁ |
| c | `metalBFraction_` | – | fraction of the metal that is metal B, bulk |
| cS | `metalBSurfaceFraction_` | – | fraction of metal B at the interface |
| ∇cS | `gradMetalBSurfaceFraction_` | 1/m | its gradient |
| x\_B | `metalBMoleFraction_` | – | mole fraction of metal B at the interface |
| φ\_α₁ | `alphaPhi1` | m³/s | metal volume flux through a face |
| φ\_α₂ | `alphaPhi2` | m³/s | gas volume flux through a face |
| φ\_αB | `alphaPhiMetalB_` | m³/s | metal-B volume flux through a face |
| ρ, ρφ | `rho`, `rhoPhi` | kg/m³, kg/s | mixture density and mass flux (corrected) |
| ν | `nu` | m²/s | mixture kinematic viscosity (corrected) |
| ρ\_A, ρ\_B, ρ₂ | `mixture.rho1()`, `rhoB_`, `mixture.rho2()` | kg/m³ | densities of metal A, metal B, gas |
| ρ\_M | `metalProperty(rho1, rhoB_)` | kg/m³ | local metal density |
| ν\_A, ν\_B, ν\_M | `mixture.nuModel1().nu()`, `nuB_`, `metalNu()` | m²/s | liquid viscosities: metal A, metal B, local metal |
| T, ∇T | `T_`, `gradT_` | K, K/m | temperature and its (lagged) gradient |
| T\_v,A, T\_v,B | `Tvap_`, `TvapB_` | K | vaporisation temperatures |
| M\_A, M\_B | `Mm_`, `MmB_` | kg/mol | molar masses |
| L\_v,A, L\_v,B | `LatentHeatVap_`, `LatentHeatVapB_` | J/kg | latent heats of vaporisation |
| σ\_A, σ\_B | `sigmaA_`, `sigmaB_` | N/m | surface tensions |
| dσ/dT\_A, dσ/dT\_B | `Marangoni_Constant_`, `dsigmadTB_` | N/(m·K) | temperature coefficients of surface tension |
| p₀ | `p0_` | Pa | ambient pressure, shared |
| R | `R_` | J/(mol·K) | gas constant, 8.314 |
| ΔT\_s | `TSmooth_` | K | width of the vapour switch, 50 |
| p\_vap | `pVap_` | Pa | recoil pressure |
| Q\_v | `Qv_` | W/m² | evaporative heat flux |
| K | inside `interface.sigmaK()` | 1/m | interface curvature |
| n̂ | `nHatM` | – | interface unit normal, ∇α₁/( |
| F\_M | `Marangoni_` | N/m³ | Marangoni force |
| ε₁ | `epsilon1_` | – | liquid fraction (melting) |
