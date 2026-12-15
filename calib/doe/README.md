# calib/doe: weld DoE stage-1 extension runs

Branch `transfer/sn400531`: the files needed to build and run the stage-1
extension runs (`runs_stage1X.csv`, 69 runs, ε 0.45) on any gpuFV PC. They were
regenerated on 14/12/2026 from Workstation10's spec and extended on 15/12/2026.
Operators: read [README_OPERATOR.md](README_OPERATOR.md).

| File | Purpose |
|---|---|
| `source/calib_ray_e045_P3000_fx90_long/` | t = 0 source case, dictionaries only. `setup.sh` copies it to `~/gpuFV/runs/` and runs blockMesh + setFields there |
| `make_doe1.py` | Case builder: plate geometry as cell fractions, graded y mesh, Sahoo dσ/dT, HS_Q/velocity/focY/ε, `run_window.sh`, `doe_case.json`. Optional columns `plate_t_mm`, `sulphur_A_wt` (CR3) and `sulphur_B_wt` (DP); a blank sulphur cell means 0.015 wt% and gives the same case as before these columns existed |
| `runs_stage1X.csv` | The runs. 13/12 extension: S1W-01/03/07 (plate twins; -02/04/05/06 dropped 15/12), S1K-01..04 (power curve), S1G-01..04 (gap), S1E-01..07 (filler ε reruns). 14/12: S1V-01..12 (power 1.75/2.25/3.0 kW × 3.5/4.5 m/min at the centre geometry, both pairs), S1N-01/02 (2.0 kW centre). 15/12: S1F-01..04 (focus), S1A-01..04 (V angle), S1S-01..04 (plate step), S1L-01..17 (space-filling), S1U-01..08 (sulphur 0.003 / 0.030 wt% in both metals, copies of S1K-01..04) |
| `ops/` | Operator scripts: `setup.sh`, `start.sh` (background chain; the list is re-read before every run), `status.sh`, `stop.sh`, `pack.sh`; `panel.py` + `DoE_panel.cmd`: local browser panel (127.0.0.1:8650) with the same actions plus choosing this PC's runs |
| `assign/<hostname>.txt` | Run IDs per PC, in run order (most important blocks first, set 15/12). An ID must be in one file only. SN-400531 runs its list with `ops/start.sh`; SN-9B1PRLV (Workstation10) keeps its own queue and run table in the same order |
| `chain_stage1x.sh` | Plain chain without an assignment file (Workstation10 style) |

Manual route (what `setup.sh` does):
```bash
cp -r ~/gpuFV/calib/doe/source/calib_ray_e045_P3000_fx90_long ~/gpuFV/runs/
cd ~/gpuFV/runs/calib_ray_e045_P3000_fx90_long && source ~/gpuFV/etc/env.sh && blockMesh && setFields
python3 ~/gpuFV/calib/doe/make_doe1.py . --check-source      # expect 19800 cut cells per field, 0 elsewhere
python3 ~/gpuFV/calib/doe/make_doe1.py . ~/gpuFV/runs ~/gpuFV S1K-01 --eps 0.45
```

Reference numbers, checked on the laptop on 14/12 against Workstation10's chain log:

| Run | Cells | Root opening | Metal volume | Metal B |
|---|---|---|---|---|
| S1K-01 | 90×52×450 = 2,106,000 | 0.1576 mm | 5.35995 mm³/mm | 2.92218 |
| S1K-02 | 90×50×450 = 2,025,000 | 0.1524 mm | 4.87554 mm³/mm | 0 |

The y-mesh sizes (ny) and root openings of the 14/12 rows match Workstation10's
table; the 15/12 rows were build-tested on the laptop (all pass checkMesh), and
S1U-01..04 also on Workstation10 (same cell counts as S1K-01/02). Each run takes 13–19 GB of disk (every 0.01 s write is kept), and the
chain stops below 60 GB free. Run-end processing (eval2, joint_pen, energy
balance) is done on Workstation10 from the packed results.
