# Running the weld DoE on this PC: operator guide

This PC runs weld simulations from a list of run IDs, one after another, on its
GPU. Each run takes about 15 to 35 hours. You don't need Claude for any of this:
every step is one command to copy and paste.

All commands go in the **Ubuntu** window. Open it from the Windows Start menu
(type "Ubuntu").

## 0. The DoE panel (easiest)

After the first `git` step in section 1, everything below can also be done
from a small page in the browser. Its buttons run the same commands as the
sections below. Workstation10 (SN-9B1PRLV) does not use the panel: it runs its
own chain.

### Opening the panel

1. In Windows Explorer, open
   `\\wsl.localhost\Ubuntu-26.04\home\<your Linux user>\gpuFV\calib\doe\ops`
   and copy `DoE_panel.cmd` to the desktop (once).
2. Double-click it. A black window opens, and the page opens in the browser at
   http://localhost:8650/.
3. **Keep the black window open while the runs go** (minimised is fine). If
   every Ubuntu window is closed, Windows can stop Ubuntu, and the runs with
   it. Closing only the browser tab is fine; double-click the file again to
   get the page back.

The coloured boxes at the top of the page always say what to do next. Buttons
that would be wrong at that moment are greyed out.

### Step 1: first start on a new PC

![First start: the panel asks for setup and for runs](img/panel_1_first_start.png)

Press **Set up this PC** and wait until the output at the bottom of the page
ends with `SETUP OK` (about 5 minutes). If a line says `FAIL`, it says what to
do; send that line to the project owner if it isn't clear.

### Step 2: choose this PC's runs

![Choosing runs: ticked runs go into this PC's queue](img/panel_2_choose_runs.png)

1. Under **All runs**, tick the runs this PC should do. The filter box helps,
   for example `S1V` or `2.5 kW`. The **PC** column shows which PC already has
   each run.
2. Under **This PC's queue**, put them in order with ▲ ▼. The runs go from the
   top down.
3. Press **Save queue**. Until then the page says "Not saved yet", and **Undo
   changes** goes back to the saved list.

Rules:
- Each run must be on one PC only. Ticking a run that is on another PC's list
  asks you to confirm a take-over. Only do that if the project owner agreed,
  and tell them, so the other PC drops it too.
- The list is saved on this PC only (`assign/<hostname>.txt`). Tell the
  project owner what you chose, so the other PCs see it.
- A list saved while a run is going is used from the next run on. The current
  run is never interrupted and can't be removed.

### Step 3: start and check

![Running normally: progress of the current run and the queue](img/panel_3_running.png)

Press **Start**. The top box should then say "Running normally", and
**Current run** shows how far the run has got, the time left and when the
solver last wrote to its log. The page updates by itself every 30 seconds; a
look once a day is enough.

When a run is finished, press **Pack** on its row and copy the files from
**Open packs folder** to the agreed place (section 7). **Pack all steps**
packs every saved time step (13 to 19 GB); only do that if asked.

To stop: **Stop after this run** (the normal way) or **Stop now** (for example
before a Windows update; the run saves its state first). **Start** continues
from where it stopped.

### When something is wrong

![A failed run and a possible stall, with what to do](img/panel_4_problem.png)

Red boxes at the top say what happened and what to do, for example:
- **Possible stall** (no log write for 30 min or more): press **Stop now**,
  wait 5 minutes, then **Start**. If it stalls again at the same point, stop it
  and tell the project owner.
- **A run failed**: the runs have already gone on to the next one. Tell the
  project owner the run ID, and press **Show log** to see the last lines.
  Don't delete anything.
- **Low disk**: pack the finished runs and copy them off. Ask the project
  owner before deleting anything.

## 1. First-time setup (once per PC)

1. Get the latest scripts:
   ```bash
   cd ~/gpuFV && git fetch origin && git checkout transfer/sn400531 && git pull
   ```
2. Check the PC and prepare the starting case (takes about 5 minutes):
   ```bash
   bash ~/gpuFV/calib/doe/ops/setup.sh
   ```
   Every step should say `OK`, and the last line should say `SETUP OK`. If a line
   says `FAIL`, it tells you what to do. Send that line to the project owner if
   it isn't clear.
3. Check the PC's name:
   ```bash
   hostname
   ```
   This PC's run list is the file `~/gpuFV/calib/doe/assign/<that name>.txt`.
   The runs in it come from the project owner, one ID per line, in run order;
   the DoE panel (section 0) can also choose them. Each ID must
   be on only one PC. The scripts refuse an ID that isn't on this PC's list, or
   that is on another PC's list too.

## 2. Starting the runs

```bash
bash ~/gpuFV/calib/doe/ops/start.sh
```

This prints the PC's IDs and `STARTED`. The runs go on in the background, but
keep one Ubuntu window (or the DoE panel window) open, minimised: if every
Ubuntu window is closed, Windows can stop Ubuntu, and the runs with it. Runs that have already finished are skipped, and
an interrupted run carries on from where it stopped. If the runs are already
going, start.sh says `ALREADY RUNNING` and does nothing.

## 3. Daily check

```bash
bash ~/gpuFV/calib/doe/ops/status.sh
```

It shows:
- the run in progress, how far it has got (t, %) and the time left (ETA);
- when the solver last wrote to its log;
- which runs have finished or failed;
- the free disk space and the GPU.

Things to look for:
- **`Chain: RUNNING`** and a recent log write (under 30 min): all is well.
- **`POSSIBLE STALL`** (no log write for 30 min or more): see section 5.
- **`Chain: NOT RUNNING`** while runs are still listed as not finished: see
  section 6.
- **Free disk below about 100 GB**: copy results off soon (section 7). The
  runs stop by themselves below 60 GB.

## 4. Stopping

- Stop after the current run ends (the normal way):
  ```bash
  bash ~/gpuFV/calib/doe/ops/stop.sh after-this-run
  ```
- Stop now, for example before a Windows update or a shutdown:
  ```bash
  bash ~/gpuFV/calib/doe/ops/stop.sh now
  ```
  The run saves its current state first; give it a few minutes.

To continue later, run `start.sh` again (section 2). It resumes from the saved
state.

## 5. On a stall or failure

1. Run `status.sh` and look at the last lines.
2. **Stall** (no log write for 30 min or more, chain still running):
   ```bash
   bash ~/gpuFV/calib/doe/ops/stop.sh now
   ```
   Wait 5 minutes, then start again:
   ```bash
   bash ~/gpuFV/calib/doe/ops/start.sh
   ```
   If it stalls again at the same point, stop it and tell the project owner.
3. **A run shows `FAILED`**: the chain has already gone on to the next run.
   Tell the project owner the run ID and send the last 30 lines of the PC's
   log:
   ```bash
   tail -30 ~/gpuFV/calib/doe/$(hostname)_chain.log
   ```
   Don't delete anything.
4. **`LOW DISK`**: copy the finished runs off this PC (section 7). Ask the
   project owner before deleting anything, then run `start.sh` again.

## 6. After a reboot, a Windows update or signing out

These stop the runs. Nothing is lost except the time since the last save
(at most 0.01 s of simulated time). Open Ubuntu and run:
```bash
bash ~/gpuFV/calib/doe/ops/start.sh
```

To avoid stops: set Windows never to sleep while plugged in, and don't sign
out. Disconnecting Remote Desktop is fine.

## 7. Handing results back

For each finished run:
```bash
bash ~/gpuFV/calib/doe/ops/pack.sh S1K-01
```
- This makes a small archive of the final results, in
  `~/gpuFV/calib/doe/packs/` (a `.tar` file plus a `.md5` file).
- Final-only packs give every result except the energy-balance check. Use
  `--all` for that.
- To include everything, meaning every saved time step (13 to 19 GB per run,
  used as PINN training data):
  ```bash
  bash ~/gpuFV/calib/doe/ops/pack.sh S1K-01 --all
  ```
- Packing never deletes or changes anything in the run.

Copy the `.tar` and `.md5` files to the agreed place: the shared drive, a USB
disk, or over Remote Desktop. In Windows Explorer the folder is
`\\wsl.localhost\Ubuntu-26.04\home\<your Linux user>\gpuFV\calib\doe\packs`.

## Where things are

| What | Where |
|---|---|
| This PC's run list | `~/gpuFV/calib/doe/assign/<hostname>.txt` |
| Log of everything the scripts did | `~/gpuFV/calib/doe/<hostname>_chain.log` |
| The runs | `~/gpuFV/runs/doe_<ID>_...` |
| Packed results | `~/gpuFV/calib/doe/packs/` |
| The run settings | `~/gpuFV/calib/doe/runs_stage1X.csv` |
