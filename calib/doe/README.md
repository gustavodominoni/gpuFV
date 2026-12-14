# calib/doe: weld DoE stage-1 extension runs

Branch `transfer/sn400531`: the files needed to build and run the stage-1
extension runs (`runs_stage1X.csv`, 22 runs, ε 0.45) on any gpuFV PC. They were
regenerated on 14/12/2026 from Workstation10's spec. Operators: read
[README_OPERATOR.md](README_OPERATOR.md).

| File | Purpose |
|---|---|
| `source/calib_ray_e045_P3000_fx90_long/` | t = 0 source case, dictionaries only. `setup.sh` copies it to `~/gpuFV/runs/` and runs blockMesh + setFields there |
| `make_doe1.py` | Case builder: plate geometry as cell fractions, graded y mesh, Sahoo dσ/dT, HS_Q/velocity/focY/ε, `run_window.sh`, `doe_case.json`. Optional `plate_t_mm` column |
| `runs_stage1X.csv` | The runs: S1W-01..07, S1K-01..04, S1G-01..04, S1E-01..07 (the extension); S1V-01..12 (power 1.75/2.25/3.0 kW × 3.5/4.5 m/min at the centre geometry, both pairs) and S1N-01/02 (2.0 kW centre), added 14/12 for the extra PCs |
| `ops/` | Operator scripts: `setup.sh`, `start.sh` (background chain), `status.sh`, `stop.sh`, `pack.sh` |
| `assign/<hostname>.txt` | Run IDs per PC. Empty until the project owner assigns them; an ID must be in one file only |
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

The y-mesh sizes (ny) and root openings of all 22 rows match Workstation10's
table. Each run takes 13–19 GB of disk (every 0.01 s write is kept), and the
chain stops below 60 GB free. Run-end processing (eval2, joint_pen, energy
balance) is done on Workstation10 from the packed results.
