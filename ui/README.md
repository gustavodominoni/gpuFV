# gpuFV UI

A local graphical front end for gpuFV runs, laid out like an engineering
simulation package (outline tree, workspace, properties panel, docked solver
console, status bar), in light and dark themes. It is **external to gpuFV**: it
only reads and writes case files, tails logs and runs command lines. gpuFV keeps
working from the terminal exactly as before, and every action the UI takes is
shown as the equivalent terminal command.

- Server: Python 3.14 + [NiceGUI](https://nicegui.io) 3.18 (Quasar/Vue components,
  ECharts plots), numpy for field files. No JavaScript build step.
- Runs inside WSL, bound to **127.0.0.1 only**; open it from the Windows browser
  at `http://localhost:8765` (WSL forwards localhost).
- Everything lives in `~/gpuFV/ui/`, with its own virtual environment
  `ui/.venv`. Nothing is installed system-wide; no shell start-up file is touched.

## Start, stop, open

```bash
bash ~/gpuFV/ui/scripts/setup_venv.sh        # once: creates ui/.venv, installs requirements.txt
bash ~/gpuFV/ui/run_ui.sh                    # foreground; Ctrl+C stops it
bash ~/gpuFV/ui/run_ui.sh --background       # detached; log in ui/.runtime/ui.log
bash ~/gpuFV/ui/run_ui.sh --status
bash ~/gpuFV/ui/run_ui.sh --stop
```

From Windows PowerShell: `wsl -d Ubuntu-26.04 -- bash -lc "bash ~/gpuFV/ui/run_ui.sh --background"`,
then open **http://localhost:8765** (the script prints the port; it takes the next
free one if 8765 is busy). `ui/windows/gpuFV-UI.cmd` does both (copy it to the
desktop; closing its minimised window stops the UI).

Server options (after `run_ui.sh [--background]`): `--port N`, `--live` (start
with dry-run off), `--replay [log]` (see Testing), `--replay-rate R`, `--config FILE`.
Deep links: `http://localhost:8765/?view=residuals&case=/home/.../runs/X&theme=dark`.

### Dry-run (on by default)

`launch.dry_run = true` in `config.toml`: Start, Stop, Resume, Write-now and the
queue only **print** their commands (console > Messages). Click the `DRY-RUN`
chip in the title bar to go live for the session (with confirmation), or set
`dry_run = false` in `config.toml`. File operations that cannot affect a run
(creating a case copy, saving settings into a writable, non-running case) are
real in both modes, always after a confirmation with a diff.

## What it does

| Area | Feature | State |
|---|---|---|
| Monitors | **Run progress**: simulated time / endTime, %, absolute step, Δt, Courant numbers, recent and average s/step, simulated ms per wall hour, ETA and finish clock, wall time, log size | done |
| | Rates are **not** gpuFV's moving average: average s/step from `events.jsonl` step timestamps (or, without events, ExecutionTime of the process's first and last step over the whole-log step count); recent rate and ETA from ExecutionTime over the last 500 steps (ETA = remaining simulated time / simulated-time rate) | done |
| | **Residuals** (log scale, one line per equation: p_rgh corrector 1 and final, Temperature, alpha.phase1, epsilon1 max residual), step or simulated-time axis, zoom, legend toggles | done |
| | **Solver statistics**: Δt (whole run and recent), Courant (max/mean), ε-loop iterations and residuals, iterations per p_rgh corrector / Temperature / alpha, phase-1 volume fraction and α bounds, wall time per step (+50-step mean, whole-run average between samples), continuity errors | done |
| | **GPU** telemetry from `nvidia-smi --query-gpu`: utilisation, memory, power, temperature, clocks (history while the UI is open), every 15 s; one call at a time, never waited on past 5 s (under WSL nvidia-smi can hang in the driver), paused 10 min after a hang; `GPUFV_UI_GPU_POLL=0` turns it off | done |
| | Incremental log tailing (remembers the offset, survives truncation), whole-run overview by seek-sampling events.jsonl or the log (multi-GB logs cost a few seeks) | done |
| Workspace | **Runs & cases** browser over configurable roots: status (running / finished / stopped / failed / not started / other solver / replay) from processes, run.json, log and launcher-log tails; progress, latest time, endTime, disk size, last activity; read-only marks; a root filter (the new-runs root by default; running cases always shown) | done |
| Setup | **Settings editor**: controlDict (endTime, writeInterval, deltaT, maxCo, maxAlphaCo, maxDeltaT), tolerances (p_rgh, p_rghFinal incl. `$p_rgh` inheritance, Temperature, alpha via the regex key), PIMPLE/MELTING controls, heat source (HS_*, Q_ramp_rate, tshift, focY, ...) with Q(t) and z(t) plots; presets "Reference" and "Fast (r05t9)"; gpuFV environment overrides (GPUFV_FP32_KERNELS, GPUFV_THERMAL_FUSED, GPUFV_MESH_BACKEND) | done |
| | **Line-level edits only** (the value span is replaced, every other byte kept; `0.04166666` stays as typed), diff before saving, backup in `<case>/.gpufv-ui/backups/`, never into the reference case, protected paths or a running case (those edits go into a new run copy) | done |
| | **Geometry & mesh** (single hex block): extents in mm, cells and simpleGrading per axis (keep the cell size, refine ×2, coarsen ×½, uniform cell size), the metal plate (setFieldsDict boxToCell, optionally kept on the y-max wall); live side and cross-section schematic (mesh lines, plate, beam path from t = 0 to endTime, focal plane, spot); estimates (cells, time step, steps and GPU run time to endTime, GPU memory) and beam/plate/mesh checks | done |
| | **Generate new case** from the edited geometry: always a NEW folder, OpenFOAM CPU tools only (blockMesh, setFields, checkMesh), verified, rolled back on failure; start fields from the case's initial/, or from another case's initial/ when it has none | done |
| | **Materials** editor: phase 1/phase 2 properties (constant/physicalProperties.*) and interface/vaporisation (phaseProperties) as a table with units and descriptions; only the number is edited (dimension prefixes kept); optional entries show the value the solver uses instead (`= cp (1100)`); live checks (melting range, Tvap > Tliquidus, positive properties) and derived values (diffusivities, Prandtl number, latent heat / cp) | done |
| | **Boundary conditions** editor (Fluent-like): patch list with mesh type and side of the block, per-field type (gpuFV's types only) with its required/optional entries, validation, add/remove entries, "Apply to other patches", patch × field overview; editable only in a case that has not run | done |
| Solution | **New run** from any case (choose the start time): copies system/constant/time dir, applies pending edits, writes `run.sh` (snapshots the binaries on first use, like `build/full_r05t9.sh`; resumable with `startFrom latestTime`) | done |
| | **Start / Resume** detached (hidden `wsl.exe` via `Start-Process`, or `setsid nohup`), **Stop** with SIGINT (or gpuFV's command file), **Write fields now** (command file); confirmation dialogs; terminal equivalents everywhere | done (dry-run tested) |
| | **Clear time steps** (toolbar / Run menu; not while running): delete everything after a chosen time, the intermediate times, every n-th, or all results (optionally the run history too); the initial time is always kept, `processor*/` copies go too; the dialog shows what goes, the space freed and a cannot-be-undone warning. Cooling-mode actions triggered after the kept latest time are forgotten and their controlDict changes undone (only where the value is still the one it set; backup in `.gpufv-ui/backups/`); refused while cooling mode is mid stop/resume | done |
| | **One-GPU queue**: starts the next case only when no gpuFVRun runs, only with auto-start on, only while the UI runs | done (dry-run tested) |
| | **Parameter sweep**: grid over any numeric setting, values kept as typed, cases created (and optionally queued), `sweep.json`; never auto-started | done |
| Results | **Melt pool** per written time (molten cells for epsilon1 > 0.5 and for T > Tsolidus, width/depth/length/volume, peak T, fusion zone from gpuFV's running maxima), cached in `ui/.runtime/cache`, plots over time | done |
| | **Compare to reference** at matching times (default: the user's CPU case), table with differences and plots | done |
| | **Experiment match**: the simulated fusion zone's x-y cross-section (fusionZone > 0.5, or Tmax > Tsolidus) against an experimental contour (CSV path, upload or paste; ImageJ exports such as AreaZF.csv as they are), with exportmeltg.py's definitions: Jaccard index (IoU), depth / width / area vs experiment, simulation-only / experiment-only areas, centring on the bottom / centroid / widest axis or the best of them; the cross-section in the middle of the fusion zone, at the best z or a chosen z, and IoU / depth / width along the weld. The surface is the metal/gas boundary at t = 0 on whichever side the gas is (LasSim_1 has it below the plate); metal beyond it is left out. Recomputed when a run writes a new time; settings in `.gpufv-ui/experiment.json`, results cached in ui/.runtime; the IoU also in Runs & cases and Compare cases | done |
| | **Experiment match** only picks solidified cross-sections (no molten metal left; an open keyhole always has liquid walls) and not the specks at the ends of the weld; when none has solidified yet it says so and the profile shades the not-solidified stretch | done |
| | **Contour compare** (like exportmeltg_gui's "Compare selected"): tick gpuFV runs and exportmeltg analyses (Simufact screenshots, read only from `experiment.exportmeltg_runs`, default `Documents\TestProject\runs`); their fusion-zone cross-sections overlaid at equal scale with a common experimental contour or each run's own (exp.csv / its Experiment match), every one scored with the same raster and centring; metrics table (depth, width, area, aspect, IoU, area vs experiment, sim-only / exp-only) with Δ to a chosen reference, exportmeltg's stored IoU alongside, Copy table (tab-separated for Excel) | done |
| | **Run report** (File menu, toolbar, palette): one self-contained HTML page per case (settings, mesh, run and timing, cooling mode, melt pool over time, experiment match with overlay, temperature and fusion-zone slices of the latest time); inline SVG charts and PNG slices, Print / Save as PDF; kept in `.gpufv-ui/reports/` | done |
| | **Field preview**: 2-D slices (cross-section x-y at the beam position, z-y at x, z-x at y) of any scalar field, binary or ASCII, true cell sizes on graded meshes, 12 colour maps, fixed range; hover value, wheel zoom/pan, **Select box** (drag) with a selection panel (stats, histogram, profile, time series, CSV); metalBFraction masked in the gas; **Region** filter: only the cells of a region (All cells, Metal, Molten metal, Gas, or one from Filters & pipeline) are drawn, the others left empty, and the colour range, the selection (stats, histogram, profile, time history), Plot over time and Playback use only its cells, each time with its own (the region's conditions read at that time); saved views keep it | done |
| | **Arrows** (ParaView's Glyph) on the Field preview slice: the in-plane part of a vector field (U by default; also **heat flux −κ∇T** in W/m², derived from the written gradT and kappa: gradT itself points towards hotter metal, the heat flows the other way), every n-th cell (~22 along the longer axis), gas / metal / both, a typical arrow fills its spacing (95th percentile of the speeds; faster ones capped), still cells (< 3 % of the max) get none | done |
| | **Plot over time** (like ParaView's): a clicked cell or the selection box (min/max/mean/volume-weighted mean), several fields on one chart (own y axes or normalised), progress/cancel, CSV; optional melt-pool width/depth/length from the Melt pool cache | done |
| | **Playback**: preload the slice at every written time (progress, cancel, 50 MB cap with an automatic every-n-th step), then play in the browser (play/pause, step, slider, 1-30 frames/s, loop); one colour range over all frames by default; PNG and WebM export | done (WebM file not played back in testing) |
| | **3-D view** ("X-ray" volume rendering, plain WebGL2, no library or CDN): one field at one time, opacity from the value (min opacity 0.01 by default so the data's outline shows, or 0; max opacity, contrast, density, a value window; in Blend an opacity holds for a layer 2 mean cells thick, so a melt pool shows solid colour however large the plate around it); a Log scale switch for the colour range (colours and the opacity curve over log10 of the value; a low end <= 0 is raised to the smallest positive value, at most 6 decades below the top); colour maps include five that are white at the low end (White-red, White-yellow-red, White-blue, White-heat, White-rainbow; Field preview has them too) and **Grey-heat** (a welding temperature scale: light grey, grey-pink, dark red, red, orange, yellow, white); modes Blend (default), Maximum (X-ray) and Average; gas hidden (alpha.phase1 < 0.5); graded meshes drawn true to size (per-axis lookup tables); outlines of the domain, plate regions A/B, Field preview's slice and selection, the beam; **surfaces** found by the same ray march (an iso-surface of the field with Ts/Tl buttons, e.g. the melt-pool shell; the metal/gas interface); **clips**: one cutting plane per axis, any of x, y and z at once (keep ≥ or ≤ each, a box cut-out with two or three); **slices** (ParaView's Slice): planes normal to x, y and/or z coloured by the field, not cut by the clip planes (cut by the clip by value), with an opacity and an outline, alone when Show volume is off; slices and surfaces sit at their depth in every mode (Maximum: a layer shows where nothing hotter lies in front of it, colder with Invert; Average: the mean of the stretch in front covers it); **streamlines** (ParaView's Stream Tracer: RK4 through U (or another vector, e.g. the heat flux) at one written time, seeds near the beam for the vapour plume, in the fastest cells, the selection box or uniform; gas, metal or both; coloured by speed or the volume field; animated dashes that move at the flow's relative speed; the volume can be hidden); camera presets, PNG; **Play over time** (all chosen times built with one colour range, downloaded once, swapped on the GPU; 400 MB cap with an automatic every-n-th step) | done (checked in headless Edge with SwiftShader; frame rate on the laptop GPU not measured) |
| | **3-D view filters**: **Threshold** (ParaView's *Threshold*): show only the cells of a pipeline region and/or inline conditions on any field or x/y/z in mm (all/any), with the kept count; during playback each frame's mask uses that frame's fields (times missing a needed field are skipped and named). **Clip by value** (ParaView's *Clip by scalar*): keep ≥ or ≤ a value of the shown field or another field (sent in a second channel, so the value still changes instantly), with a cut face coloured by the shown field and as opaque as the volume is at that value (opacity curve, window, invert, density; a slider scales it), at its true depth in Blend, Maximum and Average; it also cuts the slices, contours and the metal surface. **Multiple contours**: up to 6 iso-surfaces, each with on/off, value, colour (empty = the colour map) and opacity; Ts/Tl buttons; optional colouring by another field with its own colour map and bar. **Ruler**: click two visible points in the view (dragging still rotates) or type A and B in mm; labelled segments and a list of the last 10 with Δx/Δy/Δz (labels are not in the PNG export). **Interpolate between writes** in Play over time: time runs continuously and each picture blends the two neighbouring writes by their times (uneven intervals are fine); a cell shown in one write only (e.g. metal in one, gas in the other) fades in or out instead of switching at the midpoint; **Follow the beam** (on by default) moves the region around the beam with it between the writes (a Gaussian falloff, 3 mm or twice the travel behind the beam, 1 mm ahead), so a fast-moving melt pool travels instead of cross-fading, and stops at the laser-off time; the beam marker moves smoothly, step buttons land on writes; the time read-out stays on one line so the view does not resize while playing | done (checked in headless Edge at 1400×924; frame rate on the laptop GPU and cases above ~150k cells not measured) |
| | **Probes & plots** (`adapter/probes.py`): **Point probes** at points in mm over the written times (one or several fields; trilinear or nearest cell), with thermal metrics for temperature fields: peak T and its time, time above the solidus (linear crossings) and **t8/5** (cooling time from 1073 K to 773 K after the peak); presets; CSV. **Plot over line** (ParaView's *Plot Over Line*) between two points at one time, several fields, CSV. **Domain integrals** over time of a region (volume, volume integral, volume-weighted mean, min, max; ParaView's *Integrate Variables*). Derived fields and regions from the pipeline can be used. Points outside the mesh take the nearest cell; results are cached in memory only | done |
| | **Ruler** on Field preview: switch it on, click two points on the slice; distance and Δ in mm drawn on the chart, a third click starts over, Clear removes it | done |
| | **Filters & pipeline** (`adapter/derived.py`), one pipeline per case, stored in `ui/.runtime/pipelines/` and never inside the case, so read-only and running cases work too. **Time statistics** (ParaView's *Temporal Statistics*) of one field over a range of written times: minimum, maximum, time-weighted mean and standard deviation, the time integral ∫f dt (trapezoid rule), the time above a threshold (with Solidus/Liquidus buttons; liquid lifetime), the first and last time above it (linear crossings inside an interval), and the time of the maximum. Each is one pass over the times, cached in `ui/.runtime/cache/derived`; for a running case only the new writes are read. **Rate of change** ∂f/∂t between written times, backward or central (ParaView's *Temporal derivative*). **Regions**: conditions on any written or derived field and on x, y, z in mm, combined with all or any; built-ins are All cells, Metal, Molten metal and Gas. **Templates** save a pipeline and apply it to other runs. Derived fields appear in Field preview (slice, selection, plot over time, playback), the 3-D view (volume, frames, streamline colour) and Probes & plots like written fields, with their units (K/s, s, K·s). Statistics see only the written times; gpuFV's Tmax and fusionZone are exact per step | done |
| | **Saved views**: named presets (field, plane, slice, colour map/range, zoom, selection, playback range/speed) in `<case>/gpuFV/ui_views.json`, or `ui/.runtime/views/` for read-only cases; rename, delete, link (`&v=<name>`) | done |
| | **ParaView**: creates `<case>.foam` if missing (never in read-only/running cases), opens it on Windows; Windows path with copy buttons | done (not clicked in testing) |
| Workspace | **Compare cases** (two runs): settings diff (highlighted), env from run.sh, engine/binaries, timing (s/step, wall s per simulated ms), full dictionary diffs | done |
| | **Logs**: tail (200/1000/5000 lines), live, filter, regex, errors/warnings highlight, search of the last 50 MB, download link | done |
| | **System check**: gpuFV root, env script, build present, git commit, GPU, other gpuFVRun on the GPU, disk, WSL memory, interop, launch mode | done |
| Frame | Title bar (menus, case selector, status, mode), toolbar (run controls, view shortcuts chosen in its `...` menu and kept per browser, the current view marked), outline, properties, docked console (solver log / launcher log / UI messages), status bar (sim time, step, Δt, s/step, ETA, GPU, mode, gpuFV commit), About dialog, browser notification when a watched run finishes or fails | done |
| | **Keyboard**: Ctrl+K command palette (every view and action, type to filter, ↑ ↓ Enter), 1…9/0 the toolbar's view shortcuts, Space / ← → / Home End the visible player (3-D view, Field preview playback), R refresh, T theme, C console, P properties, Q queue, Ctrl+S save pending settings, ? the list (Help menu too). Single keys are ignored while typing in a field or with a dialog open | done |

## Editing a case (Setup)

Every Setup page stages its changes as **pending edits** (file, dictionary
path, value; a removal is a pending "(removed)"). The bar at the top of each
page lists them, with three actions:

- **Review & save** shows the line-level diff, then writes it into the case
  (writable cases only) and keeps a backup of each changed file in
  `<case>/.gpufv-ui/backups/<file>.<date-time>`.
- **Save as new run** copies the case (File > New run) with the edits applied.
- **Discard** drops them. Changing the case also drops them.

### Geometry & mesh

Edits `system/blockMeshDict` (one axis-aligned hex block: extents, cells,
simpleGrading) and the `boxToCell` plate of `system/setFieldsDict`. Nothing
is written into the selected case. **Generate new case** always makes a NEW
folder:

1. copies `system/` and `constant/` (without `polyMesh`);
2. writes the edited dictionaries (only the changed numbers differ) and
   applies the other pending Setup edits line by line;
3. rebuilds `0/` from `initial/`. A case without `initial/` (a run copy) can
   take `initial/` from another case, by default the case it was copied from
   or the reference tutorial; that choice is recorded as `initial_from` in
   `.gpufv-ui/origin.json`. A case whose `0/` is all uniform can also reuse
   it as is;
4. runs **blockMesh, setFields and checkMesh on the CPU** (OpenFOAM's
   `[mesh] env_script`, `nice` 10, timeout); never gpuFV, never the GPU;
5. checks the cell count, the single structured block and the cell centres,
   and compares the metal cell count with the plate box. A failed step
   removes the new folder and shows the tool logs.

The new case starts from t = 0 and has run.sh, a `.foam` file and
`origin.json` like every case the UI creates.

**Fine bands** (one per axis) can have a **core**: a finer uniform middle,
e.g. a joint gap, with the band's cells shrinking towards it at most the
band's growth. **Patches**: each side of the block can be moved to another
patch (Side → patch), e.g. the bottom (y max) to the top's atmosphere for an
open bottom; a patch left without a side is removed from the new
blockMeshDict (OpenFOAM ignores its entries in the field files).

**Butt joint...** (Metal plate group) sets up two plates side by side along
the beam path with a gas gap, gas above and below, in one go: plate
thickness, gap, gas layers, domain half width, gap centre (HS_bg), the cell
in the gap, a pool band around it (its width and cell), the cell through the
plates and the growth; optionally the x > gap plate is metal B and the
bottom is open. It sets the domain's x and y, the x band (gap = core), the y
band (the plates) and replaces the plate regions; review, then Generate new
case. The defaults reproduce the solver session's
`LasSim_1(test)_butt_gap0.05mm_t1mm` case (102 × 48 instead of its
hand-made 94 × 46 cells across: one growth, 1.05, for the gap and the walls).

All the **estimates** are marked as estimates. Hover a row to see what it
is based on:

- cells, cell sizes and aspect ratio come from the edited block;
- the time step comes from this case's logged steps (Courant-limited, scaled
  with the smallest cell, capped by maxDeltaT). Without a log it uses the
  gpuFV reference run (2.16e-7 s at a 33.3 µm smallest cell);
- the GPU time per step comes from this case's gpuFV log, else from the
  reference run (0.085 s/step at 364 500 cells), scaled with the cell count;
- the GPU memory is 5760 bytes per cell (measured: about 2.1 GB for
  EB_3D_coarse), compared with the GPU's total from nvidia-smi.

The reference values are in `config.toml [mesh.estimate]`.

**Two metals.** Each setFieldsDict region shows its metal (A, B, or "Other
fields"); **Add plate region** adds an A or B box (B: x from HS_bg to the
x-max wall), Remove/Restore drops or keeps a region. A new B region writes
`alpha.phase1 1` and `alpha.metalB 1`: gpuFV clamps alpha.metalB to
alpha.phase1, so a B box outside every A box needs both. The schematic draws
the plates by metal, and the estimates give the metal A/B cell counts (exact,
in setFields' region order). With metal B the GPU time per step is ×1.2 when
it comes from a case without metal B (gpuFV measured +6..17 %).

### Materials

One table for both phases (`constant/physicalProperties.phase1/.phase2`) and
one for the interface (`constant/phaseProperties`). Labels, units and help
come from `config.toml [materials]`; otherwise the description is the comment
line above the entry in the file. Only the number of a value is edited: a
dimension prefix such as `[0 2 -1 0 0 0 0]` or `nu [0 2 -1 0 0]` stays as
written. An absent optional entry shows the value the solver uses instead
(`= cp (1100)`), and typing a value adds the entry. The Checks panel is
recomputed as you type. Other top-level entries (`viscosityModel`, `phases`)
are shown read-only.

**Metal B** (`constant/physicalProperties.metalB` plus `alpha.metalB`): the
Metal B box adds it (new files, staged as pending edits) or removes it
(pending file deletes, backed up before the delete; Undo until saved). The
tables get a Metal B column; an empty interface value shows the metal A value
the solver falls back to (`= metal A (1.5)`). Values written with a dimension
prefix in the metal B file are read-only (gpuFV reads plain numbers there).

**Marangoni dσ/dT model** (`dsigmadTModel constant | sahoo`, gpuFV branch
marangoni-sahoo, ce6b64e): one model per metal (metal B: `= metal A` by
default), the `sahooCoeffs` table (A, GammaS, k1, dH, activity, optional Tmin;
metal B's empty entries show metal A's value, Tmin metal B's own Tsolidus), and
presets (Fe–S / Fe–O, A of Sahoo or Keene, 0.006 / 0.010 / 0.015 wt% S).
Switching to sahoo stages Fe–S, A 4.3e-4 and 0.010 wt%; a missing
`sahooCoeffs` block is created on save. The curve dσ/dT(T) and the values at
1800–3000 K are recomputed as you type with the solver's formula, next to what
the last run's log reports. The Checks flag what makes the solver stop
(missing coefficients, Tmin ≤ 0, negative GammaS/k1/activity, exp overflow),
an unused metal B dsigmadT, and a build that does not read `dsigmadTModel` (an
older gpuFV ignores it and runs with the constant dsigmadT). The output field
`dsigmadT` (N/(m·K)) opens centred on 0; Blue-red shows its sign.

### Boundary conditions

The patches are listed on the left with their mesh type and side of the
block (e.g. `wall · y max`). The selected patch is edited on the right, one
group per start-time field:

- the type, from gpuFV's list in `config.toml [[boundary.types]]`. The
  constraint types must match the mesh patch;
- its required entries and the optional ones that are present, each checked
  (`uniform <number>`, `uniform (x y z)`, a name). Missing optional entries
  can be added from the "Add entry" menu;
- per-face (`nonuniform`) values are shown and kept as they are.

Changing the type keeps the entries the new type understands and adds
defaults for its required ones.

The page is **editable only while the case has not run** (one time
directory, no solver log or gpuFV run record). The solver reads the
conditions from the start time and a run continues from its latest time, so
later edits would not take effect. For a case that has run, the page is
read-only and points to Geometry & mesh > Generate new case, or to File >
New run.

An edit goes into every plain-text start-time file of the field
(`initial/<field>` and `0/<field>`). setFields writes `0/alpha.phase1` as
binary data, so in a fresh case only `initial/alpha.phase1` can change. The
page warns that such an edit reaches the run only when `0/` is rebuilt from
`initial/`, which Generate new case does.

### Safety rules

- **Line-level edits only.** The value span is replaced and every other
  byte is kept (comments, alignment, number spellings). A diff comes before
  every write, and a backup is kept.
- **Read-only cases are never written.** These are the reference case, the
  protected paths (`~/OpenFOAM`, `/opt`), the read-only roots and running
  cases. Their edits can only go into a new run copy.
- **Binary data is never edited.** Field files holding binary lists (setFields
  or solver output) are refused by the editor and only summarised for display.
- New meshes are made only in new folders, with OpenFOAM's CPU tools.

### Cooling mode (Setup > Run settings)

Cooling mode is opt-in per run and off by default. It speeds up the cooling phase.

**When it acts**

1. **Laser off.** The laser goes off at `tshift + HS_Q/Q_ramp_rate`, or when the beam centre is 3·HS_a outside the domain in z, whichever comes first. If that is at or after endTime there is no cooling phase, and the setting is greyed out with the reason.
2. **Solidified.** At the first write after the laser is off that has no molten metal cell (alpha.phase1 > 0.5 and epsilon1 > 0.5), and by default where the last 50 steps needed at most 2 epsilon iterations, the UI stops the run and raises maxDeltaT (default 2e-6 s, set at start only).
3. **Important part done.** Once the metal's peak T is below 800 K, or a set time after solidification, the UI does the same with a coarse writeInterval (default 0.05 s). The interval is adjusted to endTime / round(endTime / coarse) so that endTime stays a write time. When both are due at the same write, one restart does both.

Values are only ever raised. A setting that is already high enough needs no restart.

**How a restart works**

The watcher runs in the UI server's background loop every 20 s, with or without a browser. It only acts on cases whose `.gpufv-ui/cooling.json` says `enabled`, and only while their solver runs. Each action goes through these steps, and each step is saved before its side effect, so a UI restart continues it and never repeats one:

1. Send `stop` (with write) through `gpuFV/commands.jsonl`.
2. Wait until the process has exited with `run_finished: stopped`.
3. Check that the written time directory has every file of the previous write.
4. Back up controlDict to `.gpufv-ui/cooling-<stamp>-<id>/`.
5. Edit controlDict as text.
6. Resume through run.sh: the same binaries snapshot and the same options.
7. Count the resume as confirmed once the new process has made 20 steps.

**When something goes wrong**

- If the resumed run doesn't appear within 3 min, or exits before 20 steps, the backup is restored and an error is shown. Nothing is retried; resume by hand.
- If the stop crashed or wrote an incomplete time, the run is left stopped with controlDict untouched.

**Logging and status**

- Every step is logged to `log.run` (`[cooling] ...`) and to Messages.
- The applied values go into `.gpufv-ui/origin.json` edits, together with the simulated time.
- The status bar shows the phase. Properties shows the actions.

**ETA**

The ETA in the status bar and in Run progress counts the larger time step from the expected solidification: laser off plus pool length / beam speed. That is marked ❄, and the tooltip gives the ETA without cooling mode. Geometry & mesh shows the steps and the run time with cooling mode too. These are rough: the Courant limit can keep Δt lower, and write time is not counted.

**Safety**

- A run that was started without cooling mode is only stopped when "may stop and resume the running process" is confirmed in Setup.
- DRY-RUN mode starts no action. An action begun in live mode is still finished, so a run stopped by cooling mode is always resumed.
- The run queue and Start wait while an action is between its stop and its resume.

## Architecture

```
browser (Windows)  <-- websocket -->  NiceGUI server in WSL (127.0.0.1)
                                      |
  gpufv_ui/web/        frame (shell.py), views_*.py, charts.py, theme.py, actions.py,
                       schematic.py (geometry SVG); Setup pages: views_setup.py (settings,
                       pending bar), views_geometry.py, views_materials.py, views_boundary.py
  gpufv_ui/services/   state.py (background loops), monitor.py (per-run tail + rates),
                       runqueue.py, sweep.py, replay.py
  gpufv_ui/adapter/    the ONLY gpuFV-aware code:
                       foamdict.py   tolerant dictionary reader + byte-preserving editor
                       logparse.py   pattern-driven incremental log parser, LogTail, marker scan
                       events.py     events.jsonl / run.json (schemas/) readers
                       fields.py     binary/ASCII field reader, structured grid, slices
                       meltpool.py   melt-pool metrics + cache
                       cases.py      discovery, status, protection rules, "has it run"
                       processes.py  gpuFVRun detection from /proc
                       launcher.py   run.sh, case copies, start/stop/resume/commands
                       gpu.py        nvidia-smi queries
                       geometry.py   blockMeshDict/setFieldsDict model, line-level render, estimates
                       meshgen.py    new case with a new mesh (CPU tools), verification
                       materials.py  dimensioned values, material checks
                       boundary.py   start-time field BCs: types, validation, edit plans,
                                     desired entries <-> pending edits
  config.toml          paths, command templates, file names, log patterns, settings, presets
```

- Background work runs in worker threads at a low rate and only while a browser
  is connected (the case list is refreshed every 2 minutes otherwise). Measured:
  0.2 % of one core idle, about 4 % with the live dashboard open; about 100-130 MiB.
- Each browser tab has its own context (current case, pending edits, view).
- Machine-readable outputs are used when present (`events.jsonl`, `run.json`);
  the OpenFOAM-format log is the fallback and the source of residuals.

## Adapting to gpuFV changes

Edit `config.toml` first; the defaults in `gpufv_ui/config.py` cover missing keys.

| gpuFV changes ... | edit |
|---|---|
| binary name, run arguments, env script, snapshot variables | `[gpufv]` |
| log/record/command file names or locations | `[files]` |
| a log line's wording | `[log.patterns]` (named groups; unknown lines are ignored), and `[log.markers]` for the fast step count |
| a new setting to show/edit | add a `[[settings]]` entry (file, dictionary path, unit, help) |
| a material property the solver reads | `[[materials.phase]]` / `[[materials.interface]]` (key, label, unit, help, default_from) |
| the boundary-condition types gpuFV accepts | `[[boundary.types]]` (required/optional entries and their kinds) |
| mesh tools, limits, estimate references | `[mesh]`, `[mesh.estimate]` |
| presets, env options | `[[presets]]`, `[[env_options]]` |
| case roots, protected paths, reference case | `[roots]`, `[protection]`, `[reference]` |
| events/run.json schema | `adapter/events.py` (fields are read with defaults) |
| field format, mesh layout | `adapter/fields.py` |
| how runs are launched or stopped | `adapter/launcher.py` (`RUN_SH` template) and `[launch]` |

Parsers never raise on unexpected input: a missing file or field shows
"not available" or a dash, an unknown line is skipped, an invalid pattern in
the config is reported under System check and in the Messages console.

## Testing

```bash
bash ~/gpuFV/ui/scripts/check.sh          # byte-compile, import every module, pytest (94 tests)
bash ~/gpuFV/ui/run_ui.sh --replay        # also plays tests/fixtures/log_excerpt.log into
                                          # ui/.runtime/replay/ as a live, growing run
```

- `tests/` (pytest, small fixtures copied from real files): dictionary reading,
  regex keys, `$macro` inheritance, byte-exact edits (the r05t9 preset equals the
  `sed` edit of `build/full_r05t9.sh`), insertion, unsafe values; log parsing of a
  real excerpt, chunk-independence, garbage tolerance, process restarts, log tail
  truncation, marker counting across chunk borders; events/run.json summaries and
  true averages; binary/ASCII/gzip/vector fields, grids from blockMeshDict and
  points, slices, melt-pool metrics; case discovery and status detection;
  `create_run` (copy, edits, run.sh validated with `bash -n`), protection
  refusals, dry-run start/stop/command (nothing executed), the one-GPU queue,
  sweeps; the monitor on a growing log.
- Setup editors: the blockMeshDict/setFieldsDict model (byte-identical
  render, only the numbers change), estimates and checks; the schematics
  (both views, plate, beam, degenerate extents, escaped labels); case
  generation with OpenFOAM's blockMesh/setFields/checkMesh on a 6×6×12 mesh,
  also with another case's initial/ (skipped when OpenFOAM is not installed);
  material values (dimension prefixes kept) and checks; boundary conditions
  (types, validation, binary files refused, type switches, the desired-entries
  to pending-edits sync and its inverse, going back to the file's state).
- `scripts/restart_and_probe.sh` restarts the server and requests every view
  once (server-side render check). `scripts/make_fixtures.sh` re-creates the
  fixtures (head/tail only of a run's log and events).

## Files

```
ui/README.md, config.toml, run_ui.sh, requirements.txt, requirements-lock.txt, .gitignore
ui/gpufv_ui/            package (adapter/, services/, web/)
ui/tests/               pytest tests + fixtures/
ui/scripts/             setup_venv.sh, check.sh, make_fixtures.sh, restart_and_probe.sh, measure_cpu.sh
ui/windows/gpuFV-UI.cmd Windows launcher
ui/.venv/, ui/.runtime/ (pid, port, logs, caches, queue, replay case), ui/.cache/   git-ignored
```

## Roadmap

- Live parameter changes through gpuFV's command file (`set_end_time`, pause/resume buttons; the channel already exists).
- Geometry: multi-block and graded-section meshes (now read-only), cylinder/sphere setFields regions.
- Boundary conditions: rebuild `0/` from `initial/` (rerunning setFields) in place for a case that has not run, so an
  `alpha.phase1` change takes effect without a new mesh; per-face (nonuniform) values from a file.
- Materials: temperature-dependent properties if gpuFV gains them; a material library (save/load a property set).
- Interface contour (alpha = 0.5) and beam marker on the field preview; probes; 3-D view (vtk.js) of the melt pool.
- Melt-pool metrics streamed during the run once gpuFV writes them (see hooks); calibration view: metric vs parameter across a sweep, with the reference.
- Queue runner as a small detached process, so queued runs start without the UI open.
- Per-run notes/tags and a run-history table from all `run.json` manifests.
- Case-schema-driven forms once `schemas/case.json` exists (plan.md, UI-readiness seam).
- Authentication only if the server ever has to listen beyond localhost (it does not now).

## gpuFV hooks

Done in gpuFV on 2026-10-16 (session only, no change to results; schemas/ describe them). The UI uses them when a run has them
and falls back to the log, `/proc` and run.sh for older runs:

1. **Residuals in events**: the `step` event's `solver` object has `solves` (per field: solver, number of solves, total
   iterations, first and last solve's residuals and iterations), `epsilon1` (loop iterations, mean/max residual),
   `phase1` (volume fraction, α bounds), `courant`, `interface_courant`, `continuity`. The UI: Monitors > Residuals has
   a whole-run chart sampled from events.jsonl (a few seeks, also for multi-GB runs).
2. **`<case>/gpuFV/status.json`** (schemas/status.json), rewritten atomically at every state change, at write steps and
   at most every 5 s (`gpuFVRun -statusInterval s`, option `status_interval`): state, PID, host, run id, time, step,
   Δt, wall time, recent and average s/step, ETA, last write. The UI: run status and Stop find the process through its
   PID (even under another executable name), the average rate falls back to it, and a 'running' file that is no longer
   rewritten is reported (the process ended without finishing).
3. **Process in `run.json`** (and in `case_loaded`): PID, host, user, cwd, command line.
5. **Effective options in `run.json`**: `options.session`, `options.env` (every `GPUFV_*` variable as set),
   `options.resolved` (mesh backend and block, FP32 kernel bits) and `binaries` (executable, session and core library
   paths, git). The UI: Workspace › Compare cases lists and compares them.

Still proposed (not implemented; the UI works without them):

4. **Log volume**: about 2.8 KB per step (about 2 GB per full EB_3D_coarse run). An option to print the OpenFOAM-style log every N steps, with the events carrying every step, would keep logs manageable.
6. **Melt-pool metrics in `run.json`/events** at each write (the `metrics` object in schemas/run.json), so Results need not read fields.
8. For cooling mode:
   - a live **`set` command for maxDeltaT** (and writeInterval), so no stop/resume is needed;
   - the **molten-cell count and the metal peak T in the step events**, so detection doesn't need field files and isn't tied to write times;
   - **the time a stop wrote in `status.json`/`run_finished`**, so the "complete write" check is explicit.
7. A **GPU-free validate-only mode** (for example `gpuFVRun -validate`, reading the case without touching the device) returning structured `{dict path, severity, message}` diagnostics, so the UI can check a case or a whole sweep before queueing it while another run holds the GPU.
