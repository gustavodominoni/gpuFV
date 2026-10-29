# Plan: compute only where something happens ("cell activation")

Status: plan only, 2026-10-29. Nothing built. Measurements: build/window_extent.py, window_extent2.py,
window_gas.sh, window_gas2.py, on runs/LasSim_2_16mm_1500W(2): 28x46x240 = 309,120 cells, CR3, HS_Q 1500 W, laser
off at 0.18 s, endTime 0.8 s.

## 1. Short answer

Yes, with two conditions.

**1. The gas must be made quiet first.**
- Today the gas moves at 15–75 m/s along the whole plate, even when all the metal is solid. That flow sets the
  time step, so no region is quiet enough to switch off.
- Making the gas quiet is also the cheapest speed-up of all: about 2.3× more simulated time per step, with no
  windowing.

**2. Activation should work on whole z-slabs, not on single cells.**
- Cells are stored x fastest, then y, then z. One z-slab (28 × 46 = 1288 cells) is one contiguous block of memory.
- So an "active window" from slab kA to slab kB is one contiguous range. Every kernel and solver can be told to work
  on that range only, and the data stays coalesced.
- With single-cell masks, the GPU would still read the whole arrays, and the solvers (multigrid) would not work.

## 2. What the data says

| Quantity | Value | Source |
|---|---|---|
| Cost per step vs cells | 309k cells: 0.064 s/step; 580k cells: 0.18 s/step | last 400 steps of the runs' logs |
| Metal heated ahead of the beam | at most +2..+4 mm (+13 K at +2..+4 mm, +6 K beyond) | window_extent2.py at t = 0.10, 0.14 s |
| Liquid metal behind the beam | to −3.8 .. −6.3 mm | window_extent.py, t = 0.06–0.18 s |
| Metal faster than 1 cm/s behind the beam | to −4.5 .. −7.8 mm | " |
| Gas speed | 15–54 m/s in every z bin, including 6–14 mm behind (all solid); 75 m/s at t = 0.33 s (all metal ≤ 1143 K) | window_extent2.py, window_gas2.py |
| What limits Δt | Courant number 0.1998 (limit 0.2) at Δt 2.2e-7, below maxDeltaT 5e-7, **also when everything is solid**. The limiting cell is gas 1 cell from the interface, at the far end of the plate (z 15.1–15.9 mm), not at the pool | window_gas.sh |
| Marangoni force on **solid** surfaces | 1/3 of all Marangoni forcing at t = 0.10 s, all of it at 0.33 s | window_gas2.py |

**Consequences:**
- **Cooling mode can't speed this case up.** Raising maxDeltaT from 5e-7 to 2e-6 changes nothing, because the
  Courant limit from the gas keeps Δt at 2.2e-7.
- **Where full physics is needed in the metal:** a zone from about 7 mm behind to 3 mm ahead of the beam, about 10
  mm long. On a 16 mm plate that is 50–60% of the cells; on the 25 mm plate it is about 40%.
- **The windowing gain depends on plate length:**
  - on the 16 mm plates it is moderate, about 1.8× while the laser is on;
  - on the 25 mm plates it is larger, about 2.5×;
  - for long plates, or for the cooling phase, it is large.

**Likely cause of the fast gas (to be confirmed by the S1 experiment):**
- beamWeldFoam applies the Marangoni force (dσ/dT · tangential ∇T · |∇α|) in **every** interface cell, solid or
  liquid. It applies the CSF surface-tension force everywhere too.
- On a solid surface the metal side is held by the Darcy term. The gas side of those cells is not held, so it is
  driven.
- Hot gas (median T of the fast cells is about 950 K) then keeps circulating.
- This happens in the CPU beamWeldFoam as well: it is the model, not the port.

## 3. Design

### Three slab states
| State | Where | What is computed |
|---|---|---|
| FULL | from about 7 mm behind to about 3 mm ahead of the beam, adjusted by the criteria below | everything, as today |
| THERMAL | behind FULL: solid, still | energy only: conduction with U = 0, φ = 0, ε = 0, α frozen |
| DORMANT | ahead of FULL: never heated | nothing; T, U, α keep their initial values |

The order along z is always THERMAL | FULL | DORMANT. Each is one contiguous range of slabs.

### Moving the window
- **Front (kB):** kB is at least the furthest of:
  - the beam centre + 3·w(y) + 1 mm;
  - the last slab where metal T > T_init + 5 K, + 1 mm;
  - the last slab where gas |U| > u_tol (after S1), + 1 mm.

  The window jumps forward in chunks of 16 slabs (about 1 mm). Slabs that join the window are exactly at their
  initial state, so no error enters there.
- **Back (kA):** a chunk becomes THERMAL when all of these hold for all its cells and for the next 0.5 mm:
  - metal T < TSolidus − 50 K (temperature, not ε: interface cells keep ε ≈ 1, as cooling mode showed);
  - |U| < u_tol (e.g. 1 cm/s);
  - |Δα| < 1e-6 over the last ~1000 steps.
- **Reactivation:** if any THERMAL cell gets above TSolidus − 25 K, kA moves back. This is rare: only when the
  beam path turns back or oscillates.
- **Whole domain THERMAL** (after the laser is off and the metal is solid): this is "solid mode", stage S2. The
  time step is then set by accuracy, not by flow. For example Δt up to 1e-4 s, with at most 5 K change per step.
  Implicit conduction is stable at any Δt.

### The cut planes between states
- **Flow:**
  - φ = 0 on the cut faces;
  - the momentum equation sees U = 0 in the neighbour, so the cut acts as a no-slip wall;
  - p_rgh gets zero flux, like a wall;
  - α has zero flux.

  The criteria keep the cut where the flow is below u_tol. The atmosphere patches inside the window still fix the
  pressure level.
- **Energy:**
  - v1: FULL ∪ THERMAL are solved in one matrix with the same Δt. This is exact. THERMAL cells simply have no
    convection or sources.
  - The DORMANT neighbour is a fixed temperature T_init. That is exact while the front criterion holds.
- **Optional v2 (multirate):** THERMAL is solved every N steps with Δt_w = N·Δt. The heat flux across the cut is
  summed over the N steps and handed over, so energy is conserved. The ε loop then runs on FULL only.
  - Safe because the thermal time of a cell is dx²/α ≈ (60 µm)²/7e-6 m²/s ≈ 5e-4 s, far longer than Δt ≈ 5e-7 s.

### Implementation in gpuFV (session + core)
- **The structured backend** already computes geometry from (i, j, k). A window is then the same block with
  nz' = kB − kA + 1 and an offset of kA·nx·ny.
  - Cell kernels launch over the range.
  - Face kernels treat the k-faces at the window ends as cut faces (one branch).
- **Reductions** (Courant numbers, residual norms, the ε residual maximum, melt-pool metrics) cover the window
  only. THERMAL cells add nothing to the Courant numbers, since U = 0 there.
- **Linear solvers:**
  - p_rgh GMG works on the window box with Neumann cut planes. A fixed window length keeps the hierarchy shape the
    same, so only the offset moves and nothing is rebuilt.
  - The T Krylov solve works on rows [0, kB], a contiguous block. Columns outside it go to the right-hand side.
  - The α symGS solve works on the window.
- **Heat source:** only the (i, k) columns inside the window. The session asserts that the beam footprint is
  inside.
- **Writes and restarts:**
  - Whole fields are written; frozen values are valid values.
  - The window bounds go into `<time>/uniform/gpuFV/window` and are also re-derived from the criteria at a
    restart.
- **Events:** the window bounds are reported per step, for the UI (Monitor, 3-D view).
- **Off by default** (a type A option).
  - A window that covers the whole domain must give results bitwise identical to today; that is gate G0.
  - The unstructured backend is not covered: all LasSim and EB cases are single-block meshes.

## 4. Stages (in order; each ends on its gate)

| Stage | What | Gate | Expected effect on the 1500 W 16 mm case |
|---|---|---|---|
| S0 | Measure, no code: s/step vs window length on cropped copies (80/120/240 slabs); stage profile; Δt history | – | sets the real gains below |
| S1 | Quiet the gas. Experiment: restart from 0.33 s (all solid) for ~2000 steps with (a) Marangoni × liquid-surface factor f = clamp((T − Ts)/(Tl − Ts), 0, 1) of the interface cell, (b) (a) + CSF × f. Then from 0.10 s (laser on). Option MELTING `solidSurfaceForces off` | gas speed and Δt at 0.33 s; pool metrics at 0.10–0.12 s vs unmasked; the final bead vs the experiment | Δt 2.2e-7 → maxDeltaT 5e-7 (2.3×) while the laser is on; cooling mode's 2e-6 then works |
| S2 | Solid mode: energy-only steps when the whole domain qualifies, Δt by accuracy (≤ 1e-4 s), switched in-process (no restart). Cooling mode's UI then only enables it | \|ΔT\| ≤ 1 K vs a full run over 20 ms of cooling; cooling curves at probe points over 0.1 s | 0.62 s of cooling: from ~2.8M steps today to ~6k cheap steps |
| S3 | DORMANT zone ahead (FULL behind it stays FULL) | G0 bitwise; windowed vs full over 30 ms with the laser on: pool depth/width/length within 1 cell, peak T ±1%, fusion-zone cross-sections Jaccard ≥ 0.98, metal volume ±0.1% | ~1.4× while the laser is on (16 mm), more on longer plates and early in a run |
| S4 | THERMAL wake behind (one energy matrix) | same as S3 | ~1.8× in total while the laser is on (16 mm); ~2.5× (25 mm) |
| S5 | Multirate wake (only if S0/S4 profiling shows the wake's energy solve matters) | same as S3 + energy balance | a few % more |
| S6 | UI: options (enable, margins, thresholds), window shown on Monitor and in the 3-D view, compare tool | – | – |

**Rough total for the 1500 W case.**
- Today, at Δt ≈ 2.2e-7 throughout, the run to 0.8 s is about 3.6M steps.
- After S1 with cooling mode: about 0.36M (laser on) + 0.31M (cooling) steps, about 5× fewer.
- After S2: the cooling becomes nearly free, about 10×.
- After S3 and S4: the laser-on part is about 1.8× cheaper per step, about 18× in total.
- These are estimates to be replaced by the S0–S4 measurements.

## 5. Risks and limits
- **Ejected metal and spatter leaving the window** would stop at the cut plane. The front and back criteria
  (moving metal, changing α) grow the window to keep them inside; the gate's metal-volume check catches losses.
- **Gas flow crossing a cut plane** is blocked by the cut. This is acceptable only after S1. Before S1 the gas moves
  everywhere and the window would have to be the whole domain.
- **Small windows** may become limited by launch overhead (fewer cells, the same number of kernels). S0 measures
  where s/step stops falling.
- **S1 changes the model** (type A, opt-in). It is physically justified, because a solid surface has no Marangoni
  flow. But it must be checked against the experiment, and the CPU beamWeldFoam does not have it.
- **No gain** for short plates where the pool spans most of the length, or for beams that cover the whole plate.

## 5b. As built (2026-10-29, branch active-region)

**S1:** MELTING `solidSurfaceTension no` and `solidSurfaceMarangoni no`.
- The surface-tension face force and the Marangoni force are multiplied by clamp01((T − Ts)/(Tl − Ts)).
- The gas driver turned out to be CSF on solid surfaces. Marangoni alone changed nothing.
- 1 ms, all solid: 4150 → 2043 steps.
- 1 ms with the laser on: 3377 → 2785 steps. Molten cells and peak T −1.3%, fusion-zone Jaccard 0.998.

**S2:** MELTING `solidMode yes`, with `solidModeStart`, `solidModeMargin`, `solidModeMaxDeltaT` and
`solidModeCheckInterval`.
- 1 ms all solid in 45 steps instead of 4150.
- Bulk metal T within 0.35 K.

**S0:** s/step 0.0195 / 0.0335 / 0.0482 for 80 / 160 / 240 slabs: close to proportional.

**S3 is built as a driver, not in the kernels:** `tools/active_window.py` with `tools/window_grow.py`.
- **How it works:**
  - Each segment runs a blockMesh copy of the case cut at beam + margin + chunk. The cut face joins frontAndBack,
    like the plate's end.
  - The fields are resized exactly. The cell order and each patch's face order (z fastest or z slowest, detected
    from C) give whole slabs.
  - The segment's writes are grown back to the full plate. The slabs that were never computed keep the segment's
    start values.
  - phi is recomputed by gpuFV at each restart (pcorr).
- **Why not in the kernels:** the in-kernel version would need about 160 kernel launches, the multigrid and the
  Krylov solvers to work on a sub-range with cut faces. The driver gives the same dormant-zone gain with the solver
  unchanged.
- **Not done:** S4 (the thermal-only wake) needs the in-kernel version.

## 6. Alternatives considered
- **Beam-fixed (moving) frame, with the plate flowing through the domain:** much smaller domain, but no start or
  stop transients, the gap would have to be uniform along z, and VOF transport of the solid bead smears it. Rejected.
- **Adaptive mesh refinement:** gpuFV's structured fast path assumes a fixed block. A large rework. Rejected for
  now.
- **A shorter plate or domain in the case setup:** no code needed, but it changes the experiment's geometry. The
  DORMANT zone gives the same gain automatically.
