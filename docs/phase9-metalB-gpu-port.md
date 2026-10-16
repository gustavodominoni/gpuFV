# Phase 9: how the metal-B GPU port will be built

Status: **approved by the user on 2026-10-16**, with D1 and D2 as proposed.
The CPU validation run (1b) waits for the user's go. This file implements
`docs/phase9-metalB-plan.md` (the what and why); it is the how.

## Where the work happens

- **Branch and folder.** The work lives on branch `phase9-metalB`, in its own git worktree `~/gpuFV/worktrees/metalB`.
  - Builds there go to the worktree's own `platforms/`. Main's binaries, the UI on port 8765 and the runs in `~/gpuFV/runs` are untouched.
  - The toolchain (`third_party/`), the case copies and the reference data are shared read-only through symlinks.
- **Merging.** Merging into main happens only when you say so, after the checks below pass.

## Rules for the port

1. **Same method as the original port.** Do the CPU's operations in the CPU's order, every operation rounded on its own (libbeamWeldFoam is built without FMA). Check stage by stage, then full steps.
2. **Single-metal cases don't change by a single bit.** Every new path runs only when `constant/physicalProperties.metalB` exists: there's a `metalB_` flag in the session, and the kernels take flags. With the flag off, the existing instructions run unchanged. The proof is the full suite, `tests/run_all.sh`.
3. **New arithmetic is FP64.** The existing FP32 kernel options don't reach the new terms.
4. **Correct first, fast second.** Start from existing engine operations (several small kernels), measure the step time, and fuse only what turns out to matter.

## 1. CPU reference (no GPU)

- **Source and build** (`tools/metalB_reference/`):
  - `make_source.sh <clone>` exports PR #4 at `f6c23dc` (the solver and the EB_3D_dissimilar tutorial) into `reference/beamWeldFoam-metalB-f6c23dc/`, which is git-ignored, and records `SOURCE.md5`.
  - It renames the solver to `beamWeldFoamMetalB` (files, class, type name) and the library to `libbeamWeldFoamMetalB.so` in the worktree's `platforms/lib`. It runs as `foamRun -solver beamWeldFoamMetalB`; foamRun loads `lib<solver>.so`. **The rename is the only change to PR #4.**
  - `build.sh` refuses to build if the sources differ from `SOURCE.md5`.
  - Your installed `beamWeldFoam` and `~/OpenFOAM` are not touched.
- **Extra output.** The intermediate metal-B fields (`metalBSurfaceFraction`, `gradMetalBSurfaceFraction`, `metalBMoleFraction`, `alphaPhi.metalB`) and the mixture's `nu` are written by OpenFOAM's `writeObjects` function object (`writeOption anyWrite`) in the reference cases' controlDict. The stage checks compare against them.
  - No solver code is needed for this. It replaces the `GPUFV_METALB_DUMP` switch planned before, which would have changed PR #4's source and line numbers.
  - Writing changes no number.
- **Checks.**
  - (a) `check_single_metal.sh`: with no metal B, the renamed build must match your installed beamWeldFoam bit for bit.
    - It reruns the two existing serial references of the installed solver: 60 steps from t = 0 (`reference/EB_3D_coarse_dump`) and 5 melting steps from t = 0.059 (`reference/EB_3D_coarse_t0059`).
    - It uses the same start fields and `system/`, compares every written file with `cmp`, and compares the solver lines of the logs.
    - A few CPU minutes, serial.
  - `smoke_metalB.sh`: 5 steps of EB_3D_dissimilar with metal B, checking that the intermediate fields are written.
  - (b) **Your go-ahead needed:** EB_3D_dissimilar to 3 ms, with restart states every 0.25 ms. This is about 1.5 h on 4 cores, run niced. It can run in the background while I write the GPU code.

## 2. Session (`session/beamWeldFoamModule.H`): PR #4 call by call

| PR #4 (CPU) | Where in gpuFV | How |
|---|---|---|
| `readMetalB` | constructor | Read `physicalProperties.metalB` with the same keys and defaults (`cpsolid`→`cp`, `kappasolid`→`kappa`, `Tvap`/`Mm`/`LatentHeatVap`→metal A's, `dsigmadT`→metal A's), the same three switches, and the same fatal error when `sigma` is given but metal A's `sigma` is not a constant. `alpha.metalB` is already read and written by the session, as are all fields of the start time. New fields: `alpha.metalB_0` (the old value) and `metalBFraction` (written); when a switch needs them, the surface fraction, its gradient and the mole fraction (GPU only, not written). |
| `correctMetalBFraction` | construction, and after each transport | `clamp01(alphaB/max(alpha1, small))`. The surface fraction is `fvc::average` applied twice (the existing `Fvc::averageVol`) to alpha.metalB and to alpha1, then their ratio, clamped. The boundaries are set as zero-gradient patches, then the gradient (`Fvc::grad`) and the mole fraction. |
| `transportMetalB` | `prePredictor`, after the alpha step | Old fraction from `alpha.metalB_0` and alpha1's old value. Upwind face values come from `Fvc::interpolate` with flux `alphaPhi1` and an `upwind` scheme entry the session adds (the engine already does upwind weights). Then `alphaPhiMetalB` = alphaPhi1 × that, `Fvc::div`, alphaB = old − Δt·div, the clip to [0, alpha1], and alpha.metalB's boundary conditions. |
| `correctMetalBDensity` | construction, and after each transport | rho = ((α1ρ1 + α2ρ2) + αB(ρB − ρ1)); rhoPhi the same way with the fluxes; nu from the blended dynamic viscosity. Replaces `rho`, `rhoPhi`, `nu` and the numerator the energy equation uses as μ. |
| `metalProperty` in `updateProperties` | every step | Each metal property becomes the field a + f·(b − a), then the existing mixing with alpha1/alpha2, for cp, cpsolid, kappa, kappasolid, TSolidus, TLiquidus, LatentHeat and beta. |
| initial epsilon1 | `initialize` | TSolidus and TLiquidus from the blended properties. |
| Marangoni and pVap (momentum) | `updateProperties`, where gpuFV already computes them | `BeamMomentumCall` extended (section 3). |
| `surfaceTensionForce` | `pressureCorrector` | When `sigma` differs: interpolate(σK·(1 + cS·(σB/σA − 1)))·snGrad(alpha1), plus the existing interpolate(pVap)·snGrad(alpha1). |
| Qv and its linearisation (thermal loop) | ε-loop | `BeamThermoCall` extended (section 3). |

The exact order of each expression (which products are evaluated first, as scalars or fields) goes into `docs/phase9-metalB-spec.md` before any code, together with the old-time questions:
- **T1:** when rho's old value is first stored in step 1, before or after the metal-B correction. OpenFOAM stores an old value at the first `oldTime()` access, so the spec has to say where that is.
- **T2:** the old alpha.metalB.
- **T3:** the subcycled, MULES-corrected `alphaPhi1`.
- **T4:** how much the clip breaks conservation.
- **T5:** the boundary values of the double average.
- **T6:** μ in the energy equation.

## 3. Engine (core)

- **`FieldOp::minimum`**, min(a, b) for the clip: new and small. Everything else in section 2 uses existing operations.
- **`BeamMomentumCall`** gets optional inputs: surface fraction, its gradient, mole fraction; the constants dsigmadT of A and B, σB − σA, and metal B's vapour constants. Its flags are blended dsigmadT, solutal term, and metal-B vapour.
  - Flags off: the current code, unchanged.
  - Flags on: PR #4's expressions in its order. The Marangoni order changes too: the PR projects the surface-tension gradient, (∇σ − n(n·∇σ))·|∇α|, instead of dsigmadT·(∇T − n(n·∇T))·|∇α|.
- **`BeamThermoCall`** gets the optional mole fraction and metal B's evaporation constants. When on, it computes QvA, QvB, Qv and dQv/dT as the PR does, so the source, linearisation and matrix coefficients come out the same way. The shortcut for cold cells stays only where it is exact for both metals.
- No change to the alpha step, MULES, the pressure solve or the linear solvers.

## 4. Checks (in order; each must pass before the next)

1. **Unit tests:** the new operation, and the extended kernels against host implementations of the PR's formulas.
2. **Single-metal regression:** `tests/run_all.sh`, everything bitwise as on main.
3. **Stage checks** (`gpuFVBeamCheck`, metal-B stages) against the dump of the reference run:
   - the blended properties;
   - the fraction, surface fraction and mole fraction;
   - one step of transport;
   - rho, rhoPhi and nu;
   - Marangoni and pVap;
   - Qv and the ε loop.
   Pointwise stages must be bitwise, as today; stages with solves must agree within what the solver tolerance allows.
4. **Full steps:**
   - one step from a mixing restart, with tight solvers;
   - 60 steps from t = 0 of EB_3D_dissimilar;
   - both against `foamRun -solver beamWeldFoamMetalB`, as `run_beam_step` / `run_beam_from0` do.
5. **Sanity cases**, like the PR's own: metal B given metal A's properties equals the single-metal run; metal-B volume conserved; ρB = 2ρA stays stable.

## 5. Validation and speed

Then EB_3D_dissimilar to 3 ms on the GPU against the CPU window:
- metal-B volume;
- metalBFraction in the pool;
- melt-pool depth and width;
- peak temperature;
- molten cells.

The step-time cost is measured, not assumed. My estimate is a few ms per 85 ms step for the transport and property operations, plus about 1 ms for the surface-fraction averages when a surface switch is on. Fusing kernels comes after that, and only if worthwhile.

## 6. Order of work (commits on the branch)

1. The spec (`docs/phase9-metalB-spec.md`).
2. The CPU reference build and check (a). The validation run (b) starts once you agree to it.
3. Engine additions and unit tests.
4. Session code for the bulk properties, transport and density, with their stage checks.
5. The surface terms (Marangoni, surface tension, Raoult), with their stage checks.
6. Full-step checks and the single-metal regression suite.
7. The validation window and the speed measurement.
8. UI: the Metal B column, plate regions per metal, "Add plate region", `metalBFraction` in Results.

## 7. Agents (asked for by the user on 2026-10-16)

| Work | Who | Why |
|---|---|---|
| 1. Spec | **2 openfoam-reader agents (Opus), in parallel, read-only.** Part A: bulk terms (readMetalB, fraction, transport, density, properties; T1–T4, T6). Part B: surface terms (surface fraction, Marangoni, surface tension, Raoult pVap/Qv; T5). | They trace the source into cited expression trees. I check the citations against the source and write `docs/phase9-metalB-spec.md` |
| 2. CPU reference build, check (a), smoke run | Scripts by me; **gpufv-runner (Haiku)** runs them | A plain build-and-verify run |
| 3–5. Engine and session code | **Main session** | Matching the CPU bit for bit needs the accumulated context. Short edit-build-compare debug loops also stay here |
| Unit tests, stage checks, `run_all` regression (about 40 min) | **gpufv-runner (Haiku)**, in the background while the next part is written | Keeps logs out of the main context. One GPU job at a time |
| Before merging to main | **1 review agent (Opus)**: reads the branch diff against the spec | Looks for changes to the single-metal path and for order mismatches |
| 8. UI | **1 Opus agent in the background**, as for the Materials/BC pages. The main session verifies and commits | Self-contained, and runs alongside the numerics |
| Pushes | **gpufv-github**, only when the user asks | As before |

**Not used:**
- Parallel coding agents on the numerics: there is one GPU and one build tree per branch.
- gpufv-researcher: no open research question.

## Needed from you

- **The go-ahead for (1b)**, the CPU run of EB_3D_dissimilar to 3 ms (about 1.5 h on 4 cores, niced), and **how many cores** to use. On hold: the user said to wait a bit (2026-10-16).
- D1 (pin PR #4 at `f6c23dc`) and D2 (a renamed reference solver inside `~/gpuFV`): approved with the plan.
