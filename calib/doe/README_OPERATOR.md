# Running the weld DoE on this PC: operator guide

This PC runs weld simulations from a list of run IDs, one after another, on its
GPU. Each run takes about 15 to 35 hours. You don't need Claude for any of this:
every step is one command to copy and paste.

All commands go in the **Ubuntu** window. Open it from the Windows Start menu
(type "Ubuntu").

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
   The project owner decides which runs go in it, one ID per line. Each ID must
   be on only one PC. The scripts refuse an ID that isn't on this PC's list, or
   that is on another PC's list too.

## 2. Starting the runs

```bash
bash ~/gpuFV/calib/doe/ops/start.sh
```

This prints the PC's IDs and `STARTED`. Then you can close the window: the runs
keep going in the background. Runs that have already finished are skipped, and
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
