# CPU baseline: LasSim_1 on beamWeldFoam (OpenFOAM-13)

Run on 2026-10-02 with `scripts/baseline/run_baseline.sh 110` (58 min total).
All runs restart from the user's own 8-rank run at t = 0.007 s, using copies
in `reference/baseline/` (the original case was only read). Every run was
niced (19) on an otherwise idle machine: Core Ultra 9 185H, WSL with 22 CPUs
and 7.6 GB RAM, Windows "Balanced" power plan, on AC power.

Per-run outputs are in `reference/baseline/<run>/`:

- `log.foamRun`
- `stats.json` (written by `parse_log.py`)
- `solvers.used`
- `compare.json` (written by `compare_fields.py`)

## Runs

| Run | Ranks | Steps | p_rgh (tol / relTol) | p_rghFinal | Temperature |
|---|---|---|---|---|---|
| base8 | 8 | 250 (0.007 → 0.0071) | 1e-12 / 0 | 1e-12 / 0 | 1e-12 |
| tol8 | 8 | 250 | 1e-8 / 0.01 | 1e-9 / 0 | 1e-10 |
| tol8b | 8 | 250 | 1e-7 / 0.05 | 1e-8 / 0 | 1e-9 |
| base1 | 1 | 30 | 1e-12 / 0 | 1e-12 / 0 | 1e-12 |

base8 and base1 use the case's own fvSolution unchanged.

## Cost per step

Δt stayed at maxDeltaT = 4e-7 in every run, so 1 ms of simulated time is 2,500 steps.

| Run | Wall s/step | CPU s/step | p_rgh iterations/step (correctors 1/2/3) | T iterations/step | α iterations/step | ε correctors/step |
|---|---|---|---|---|---|---|
| base8 | **5.59** | 5.59 | 33.4 (18.4 / 10 / 5) | 2 | 0 | 1 |
| tol8 | **2.90** | 2.89 | 6.0 (2 / 2 / 2) | 1 | 0 | 1 |
| tol8b | 3.35 | 3.35 | 3.8 (1 / 1 / 1.8) | 1 | 0 | 1 |
| base1 | 16.46 | 12.36 | 26.1 (12.1 / 9 / 5) | 1 | 0 | 1 |

### What the numbers show

- **Historical vs measured rate.**
  - The user's original 8-rank run averaged 3.89 s/step: about 2 h 42 min per 1 ms, from the `processor0/0.001 … 0.007` write timestamps.
  - base8 measured 5.59 s/step on the same inputs. CPU time equals wall time, so the extra time is CPU speed (clocks under the Balanced plan or thermal limits), not I/O or waiting.
  - **gpuFV speedups are quoted against 3.89 s/step**, the faster of the two, so they are not inflated.
- **Timing noise.** tol8b is slower than tol8 even though it runs fewer iterations. The run-to-run noise on this laptop is therefore about ±15%. Single runs that differ by less than that are not meaningful.
- **Pressure is only about half the cost.**
  - Dropping p_rgh from 33 to 6 GAMG iterations saves about 2.7 s/step, roughly 0.1 s per iteration.
  - The remaining ~2.5–3 s/step is everything else: alpha/MULES, property updates, the heat-source column trace, assembly, the T solve and I/O bookkeeping.
  - The GPU port therefore has to speed up the pointwise and assembly work as well as the pressure solve. This supports the fused-kernel design (plan, decision 5).
- **8-rank scaling.**
  - 8 ranks are 2.9× faster than 1 rank in wall time, a parallel efficiency of 37%. The code is memory-bandwidth bound.
  - The serial run also has 33% more wall time than CPU time. This is unexplained; memory pressure in the 7.6 GB WSL VM is the likely cause.
- **Preconditioner effect.** DILU-PBiCGStab for T needs 2 iterations on 8 ranks but 1 in serial. In parallel, the preconditioner is applied separately within each processor's block, which makes it weaker.

## Tolerance study: effect on the solution after 250 steps

Each run is compared against base8 at t = 0.0071. Relative errors are measured against max |field| ("max rel") or as a volume-weighted RMS ("rms rel").

| Field | tol8: max abs | tol8: max rel | tol8: rms rel | tol8b: max rel | Change over the run itself (base8, 0.007 → 0.0071): max rel |
|---|---|---|---|---|---|
| Temperature | 6.0e-3 K | 1.0e-5 | 8.3e-7 | 1.0e-5 | 4.4e-3 (2.6 K) |
| U | 5.8e-9 m/s | 1.5e-3 | 1.4e-5 | 1.5e-3 | 2.1e-2 |
| p_rgh | 3.2e-4 Pa | 3.9e-4 | 1.2e-5 | 3.9e-4 | 4.2e-3 |
| alpha.phase1, epsilon1 | 0 | 0 | 0 | 0 | 0 |

- **Temperature.** tol8 and tol8b give the same temperature difference to 12 digits. This difference comes entirely from the T solve stopping after 1 iteration instead of 2. Even so, it is about 0.2% of how much the temperature changes over the run.
- **Velocity.** The flow is essentially at rest (|U| < 4e-6 m/s), so the U differences are noise on a near-zero field.

## Limitation: these steps are before any melting

At t = 0.007 → 0.0071 the metal reaches only T_max ≈ 600 K, and **no cell is liquid or mushy**. Other signs that the physics is quiet:

- max Co ≈ 5e-8 and alpha Co = 0;
- the α solves take 0 iterations;
- each step uses a single ε corrector.

This window measures the heating phase, and the user's historical 0–7 ms rate comes from that same phase. When melting starts, the cost per step should rise:

- the ε loop can run up to 101 correctors;
- MULES has a moving interface to transport;
- Marangoni flow and recoil pressure drive the velocity;
- Δt may drop below maxDeltaT once maxCo or maxAlphaCo limits it.

Consequences:

1. **The "12 days for the full run" figure is probably optimistic for the CPU.** Measured GPU speedups in the melting phase are likely to be larger than in this window.
2. **The tolerance study cannot yet answer the fusion-zone question.** With no melting there is no fusion zone to compare. In the heating phase, tol8 halves the step cost with negligible field change. Whether it is safe for the melt pool needs a run that melts.
3. **Next baseline, which needs the user's go-ahead.** Repeat base8 and tol8 over a window where melting is active:
   - from a later state of the user's run, once it has melted; or
   - on the EB_3D_coarse tutorial (364,500 cells, melts early), which is cheap.

   The same scripts work by setting `GPUFV_BASELINE_START` and the source case.

## Settings for CPU vs GPU comparisons

- **Primary benchmark:** the case's own fvSolution (1e-12, relTol 0), the settings the user runs with. GPU timings are compared against 3.89 s/step on 8 ranks.
- **Secondary benchmark:** tol8 settings, reported alongside, with 2.90 s/step as their CPU reference.
- Tolerances are always applied to OpenFOAM's normalized residual (plan, trap 7), so both codes stop on the same criterion.
