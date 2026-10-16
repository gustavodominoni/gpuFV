# Phase 9 plan: the second metal (metal B) in gpuFV

Status: **draft for approval** (2026-10-16). Nothing below has started. Since
ad12d58, gpuFV warns when a case has `constant/physicalProperties.metalB`
and runs it as one metal.

## Goal

gpuFV should reproduce beamWeldFoam's optional second metal to round-off, the
same way it reproduces the single-metal solver today, and the UI should be
able to set up and show dissimilar welds, including plates of different
thickness.

The reference is your fork, **gustavodominoni/beamWeldFoam PR #4** (branch
`claude/simulation-speed-improvements-nlsjgc`, commit `f6c23dc`, 25 Sep).
It is **not merged** into master, and your installed solver is master
`e5088f4`.

## Decisions needed from you

| # | Question | Proposal |
|---|---|---|
| D1 | Which version is the reference? | Pin PR #4 at `f6c23dc`. If the PR changes or is merged differently, I re-check the spec against the new version before porting further. |
| D2 | How is the CPU reference built? | Copy the source to `~/gpuFV/reference/beamWeldFoam-metalB-f6c23dc/` and build it as a **renamed** solver, `beamWeldFoamMetalB` (`libbeamWeldFoamMetalB.so` in `~/gpuFV/platforms`). It then can't clash with your installed beamWeldFoam, and nothing in `~/OpenFOAM` is touched. The alternative: you merge PR #4 and rebuild your own install, and gpuFV's checks use that. |
| D3 | CPU runs (your go-ahead) | (a) Short oracle runs: one step, and 60 steps from t = 0, a few minutes each. (b) **One reference window of EB_3D_dissimilar on the CPU to t = 3 ms.** The PR measured about 1800 s per simulated ms on 4 cores, so about 1.5 h on 4 cores. The metals start mixing at about 1.5 ms. The rank count is your choice. |
| D4 | Change type | Cases **without** `physicalProperties.metalB` must stay **bitwise identical** (type S, checked with the full test suite). The metal-B path is new physics, checked against the CPU reference (D2). |

## What PR #4 does (the part to port)

It is active only when `constant/physicalProperties.metalB` exists; otherwise
the solver is unchanged. Source: `metalB.C` (436 lines) plus changes to
`beamWeldFoam.C/H`, `updateProperties.C`, `momentumPredictor.C` and
`thermophysicalPredictor.C`.

1. **Reading.**
   - Required: `rho`, `nu`, `cp`, `kappa`, `Tsolidus`, `Tliquidus`, `LatentHeat` and `beta` for metal B.
   - Optional, with fallbacks: `cpsolid` and `kappasolid` (default to `cp` and `kappa`); `Tvap`, `Mm` and `LatentHeatVap` (default to metal A's from `phaseProperties`); `sigma` (only allowed if metal A's `sigma` is a constant); `dsigmadT`.
   - Three switches record whether the vapour properties, `sigma` and `dsigmadT` differ from metal A's. Each extra term runs only when its switch is on.
2. **Fields.**
   - `alpha.metalB`: the volume fraction of metal B, read and written.
   - `metalBFraction` = clamp(alpha.metalB/max(alpha1, small), 0, 1), written.
   - Created only when a switch needs them: `metalBSurfaceFraction` (the ratio of the twice-averaged `fvc::average` of alpha.metalB and alpha1, zero-gradient boundaries), its gradient, and the mole fraction of metal B (for Raoult's law).
3. **Transport, after the alpha step, every step.**
   - The flux is `alphaPhiMetalB = alphaPhi1 * upwind(old metalBFraction)`.
   - The update is explicit: alpha.metalB = old value − Δt·div(alphaPhiMetalB).
   - The result is clipped to [0, alpha1].
   - There is no physical diffusion: the metals mix only through flow, plus the numerical diffusion of the upwind scheme.
4. **Mixture.**
   - Density: rho = α1ρ1 + α2ρ2 + αB(ρB − ρ1).
   - Mass flux: rhoPhi = alphaPhi1·ρ1 + alphaPhi2·ρ2 + alphaPhiMetalB·(ρB − ρ1).
   - Viscosity: nu is rebuilt from the blended dynamic viscosity of the metal. The same numerator is used as μ in the energy equation.
   - These are applied at construction and after each transport step.
5. **Properties.** Each metal property becomes a + metalBFraction·(b − a): cp, cpsolid, kappa, kappasolid, TSolidus, TLiquidus, LatentHeat and beta. This also applies to the initial liquid fraction at construction.
6. **Surface terms.**
   - The thermal Marangoni term uses the blended `dsigmadT`.
   - A solutal Marangoni term is added: (σB − σA)·∇(surface fraction), projected onto the surface.
   - The surface tension in the surface-tension force is blended between the metals.
   - The recoil pressure and the evaporative cooling (and its linearisation) become sums over the two metals, each weighted by its mole fraction (Raoult's law) and switched on around its own vapourisation temperature.

## Steps (each ends on its check, one build/test cycle per step)

**Step 0: specification and reference (no GPU)**
- Write `docs/phase9-metalB-spec.md`: the exact call order and operation order (to match the CPU to round-off), and every old-time access. Known traps:
  - **T1:** in the first step, rho's old value is stored by `mixture.correct()`, before the metal-B density correction. gpuFV models rho's old time explicitly, so this needs a precise rule.
  - **T2:** the transport uses the *old* alpha.metalB and alpha1, so gpuFV needs an old-time copy of alpha.metalB.
  - **T3:** `alphaPhi1` is the subcycle-accumulated, MULES-corrected flux.
  - **T4:** the clip to [0, alpha1] breaks conservation where it clips. Report how much.
  - **T5:** the boundary values of the double `fvc::average` and of the zero-gradient surface fraction.
  - **T6:** in the energy equation, μ equals the corrected `nu` numerator. gpuFV already reuses that field, which must stay true.
  - **T7:** `damperSwitch` stays unsupported.
- Build the renamed CPU reference (D2). Check: `foamRun -solver beamWeldFoamMetalB` on EB_3D_coarse (no metal B) gives the same result as your installed beamWeldFoam, bit for bit. That proves the build.
- Copy EB_3D_dissimilar into `~/gpuFV/cases/`. Run the CPU reference to a mixing time (D3b) and keep restart states, as for EB_3D_coarse.

**Step 1: session and engine (single-metal path untouched)**
- **Session** (`session/beamWeldFoamModule.H`):
  - read `physicalProperties.metalB` with the same defaults and switches;
  - add the fields, including alpha.metalB's old value;
  - transport after the alpha step;
  - the density, viscosity and mass-flux correction;
  - the blended properties in `updateProperties`, and the initialisation;
  - writing alpha.metalB and metalBFraction.
  - Most of this is built from existing engine operations (scale, add, multiply, clamp, `fvc::average`, grad, interpolate), in the CPU's operation order.
- **Engine:**
  - (a) the upwind face value of a cell field, chosen by flux sign, if no existing operation does it;
  - (b) `BeamMomentumCall` gains the blended `dsigmadT`, the solutal term and the Raoult recoil pressure, as optional inputs;
  - (c) `BeamThermoCall` gains the two-metal evaporative cooling and its linearisation;
  - (d) the blended surface tension in the surface-tension force.
  - Each new branch runs only when metal B is on, so the existing kernels' single-metal arithmetic doesn't change.
- Replace the warning with real support. Combinations that aren't ported still stop with a clear message.

**Step 2: oracle checks (FP64, tight solvers, GPU vs the CPU reference)**
- Stage checks with a metal-B variant of `gpuFVBeamCheck`: properties, transport, density and flux, Marangoni, recoil pressure, evaporative cooling.
- One full step from a mixing restart, and 60 steps from t = 0 on EB_3D_dissimilar, with the same gates as `run_beam_step` and `run_beam_from0`.
- The full test suite (`tests/run_all.sh`) for the **single-metal regression**: every existing comparison bitwise as before (D4).

**Step 3: validation and speed (default settings)**
- EB_3D_dissimilar to 3 ms on the GPU against the CPU window:
  - metal-B volume conservation (the PR reports within 0.003 %);
  - metalBFraction in the pool (the dilution);
  - melt-pool depth and width;
  - peak temperature;
  - molten cells.
  - These follow the same rules as the existing 1 ms melt check.
- Step time against EB_3D_coarse: report what metal B costs. It should be small (one explicit transport and a few cell operations per step), but I'll measure it, not assume it.
- Start with every new kernel in FP64. Whether any of them moves to FP32 is a separate later decision, as for the existing kernels.

**Step 4: UI**
- **Materials:** a "Metal B" column from `physicalProperties.metalB`, with its vapour and surface entries showing "= metal A" fallbacks, plus checks (Ts < Tl, Tvap).
- **Geometry & mesh:**
  - each plate region shows its metal (A, or B through `alpha.metalB`);
  - an "Add plate region" button, which also covers plates of different thickness;
  - the schematic is coloured by metal.
- **Results:** `metalBFraction` in the field preview, and melt-pool figures per metal.
- Drop the `[[unsupported_files]]` entry once gpuFV supports metal B.

**Step 5:** documentation (`docs/status.md`, this plan's results), local commits, and a push when you say so.

## Risks and notes

- **PR #4 is unmerged and may change.** Pinning `f6c23dc` (D1) keeps the target fixed.
- **Different thickness needs no new physics:** separate `boxToCell` regions with their own y ranges, for metal A and for metal B. This works in PR #4 already, and gpuFV gets it with the port.
- **Out of scope:** more than two metals, and physical diffusion between the metals (PR #4 has none). Both would need a CPU reference first.
- **Validation is against the CPU model only.** Whether the model matches real dissimilar welds is a separate question, with experimental data and the representative property values in the tutorial.
