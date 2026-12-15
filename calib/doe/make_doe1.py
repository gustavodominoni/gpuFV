#!/usr/bin/env python3
"""DoE stage 1 case builder (runs_stage1X.csv; regenerated 2026-12-14 from Workstation10's spec, with plate_t_mm).

Each run is made from the e045 fx90 CR3/DP t = 0 case (the stage-0 source), as make_doe0.sh:
  - Sahoo Fe-S dsigmadT (CR3 sulphur 0.015 % for both metals, user 11-27); CR3/CR3 runs drop metal B (as S0-02);
  - HS_Q, HS_velocity, focY from the CSV; endTime from the CSV; writes every 0.01 s;
  - optional --eps: HS_fresnelEpsilon (default: keep the source's 0.45; the case name gets _eNNN if changed).
Plate geometry (mm, y grows down the beam, laser-side top surface at y = 1):
  - gap g at the laser-side joint corners; the +x plate (DP, or CR3 in CR3/CR3) lowered by the step s;
  - plate angle th: each plate rotated about its laser-side joint corner into a V, outer corners up toward the laser,
    the +x plate the mirror of the -x plate; root opening = g + (tL + tR) sin th;
  - alpha.phase1 / alpha.metalB written as CELL FRACTIONS (24 x 24 sub-samples per cell in x-y, z-invariant).
  - plate_t_mm (CSV, optional): both plates that thick (default CR3 1.0, DP 1.2).
  - sulphur_A_wt / sulphur_B_wt (CSV, optional): Sahoo activity of CR3 / DP in wt% (default 0.015 both; blank
    gives the same phaseProperties / physicalProperties.metalB text as before these columns existed).
Mesh: flat runs (s = 0 and th = 0, no plate_t_mm) keep the source fx90 mesh (90 x 46 x 450). The others get uniform
0.05 mm y cells over the plates' full y extent, graded beyond; the domain goes to y 3.5 mm when the plate bottom is
below y 2.45 mm (plate_t_mm runs: max(3, ceil((ymax + 0.8)/0.25) 0.25)). x (22.5 um at the joint) and z are unchanged.

Usage: make_doe1.py <source case> <runs dir> <gpuFV root> [run ids] [--eps 0.45] [--csv runs_stage1X.csv]
       make_doe1.py <source case> --check-source     (fraction writer vs the source's setFields alpha, flat 0.05 gap)
"""
import argparse, csv, json, math, os, re, shutil, subprocess, sys
import numpy as np

HB = 0.05          # mm, uniform y cell size over the plates
NS = 24            # sub-samples per cell and direction for the cell fractions
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------- OpenFOAM list I/O
def _fmt(buf):
    m = re.search(rb'format\s+(\w+);', buf)
    return m.group(1).decode() if m else 'ascii'


def read_points(path):
    buf = open(path, 'rb').read()
    hdr_end = buf.index(b'}', buf.index(b'FoamFile')) + 1
    m = re.compile(rb'\n\s*(\d+)\s*\(').search(buf, hdr_end)
    n, p = int(m.group(1)), m.end()
    if _fmt(buf) == 'binary':
        a = np.frombuffer(buf[p:p + n * 24], '<f8').reshape(n, 3)
        assert buf[p + n * 24:p + n * 24 + 1] == b')', 'points: bad binary list end'
        return a
    body = buf[p:buf.index(b'\n)', p)].decode()
    return np.array([[float(v) for v in t.split()] for t in re.findall(r'\(([^()]*)\)', body)])


def rewrite_scalar_field(src, dst, values):
    """Copy src (volScalarField, nonuniform List<scalar>) to dst with the internal values replaced."""
    buf = open(src, 'rb').read()
    m = re.compile(rb'internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(').search(buf)
    if not m:
        raise SystemExit(f'{src}: no nonuniform List<scalar> internalField')
    n, p = int(m.group(1)), m.end()
    binary = _fmt(buf) == 'binary'
    end = p + n * 8 if binary else buf.index(b')', p)
    assert buf[end:end + 1] == b')', f'{src}: bad list end'
    v = np.asarray(values, float)
    data = v.astype('<f8').tobytes() if binary else ('\n' + '\n'.join(f'{x:.10g}' for x in v) + '\n').encode()
    out = buf[:m.start(1)] + str(v.size).encode() + b'\n(' + data + buf[end:]
    open(dst, 'wb').write(out)


def read_scalar_field(path):
    buf = open(path, 'rb').read()
    m = re.compile(rb'internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(').search(buf)
    n, p = int(m.group(1)), m.end()
    if _fmt(buf) == 'binary':
        return np.frombuffer(buf[p:p + n * 8], '<f8').copy()
    return np.array(buf[p:buf.index(b')', p)].split(), float)


# ----------------------------------------------------------------------------------------------- geometry
def plates(g, s, th_deg, tR, tL=1.0):
    """The two plates as (pivot, d, n, t): inside if u = (p-P).d >= 0 and 0 <= v = (p-P).n <= t. Units mm."""
    th = math.radians(th_deg)
    c, sn = math.cos(th), math.sin(th)
    left = ((-g / 2, 1.0), (-c, -sn), (-sn, c), tL)
    right = ((g / 2, 1.0 + s), (c, -sn), (sn, c), tR)
    return left, right


def y_extent(g, s, th_deg, tR, tL=1.0):
    th = math.radians(th_deg)
    L = 2.5 - g / 2
    ymin = 1.0 - L * math.tan(th)                                   # outer top corners at x = -+2.5 (s >= 0)
    ymax = max(1.0 + tL * math.cos(th), 1.0 + s + tR * math.cos(th))  # inner bottom corners
    return ymin, ymax


def fractions(xf, yf, g, s, th_deg, tR, tL=1.0):
    """Cell fractions of the -x and +x plates for one z layer, flattened with x fastest (blockMesh order)."""
    def sub(f):
        f = np.asarray(f)
        a = (np.arange(NS) + 0.5) / NS
        return (f[:-1, None] + (f[1:] - f[:-1])[:, None] * a[None, :]).ravel()
    X, Y = np.meshgrid(sub(xf), sub(yf))                            # (ny*NS, nx*NS)
    out = []
    for P, d, n, t in plates(g, s, th_deg, tR, tL):
        dx, dy = X - P[0], Y - P[1]
        u = dx * d[0] + dy * d[1]
        v = dx * n[0] + dy * n[1]
        m = (u >= 0) & (v >= 0) & (v <= t)
        ny, nx = len(yf) - 1, len(xf) - 1
        out.append(m.reshape(ny, NS, nx, NS).mean(axis=(1, 3)).ravel())
    return out


def graded(L, toward_far):
    """Cells for a graded y region of length L that starts at HB next to the band. Returns (n, last/first ratio)."""
    if L <= HB * 1.5:
        return max(1, round(L / HB)), 1.0
    q0 = 1.065
    n = max(2, round(math.log(1 + L * (q0 - 1) / HB) / math.log(q0)))
    lo, hi = 1.0 + 1e-12, 2.0
    if HB * n >= L:
        return max(1, round(L / HB)), 1.0
    for _ in range(200):                                            # HB (q^n - 1)/(q - 1) = L
        q = 0.5 * (lo + hi)
        if HB * (q ** n - 1) / (q - 1) < L:
            lo = q
        else:
            hi = q
    r = q ** (n - 1)
    return n, (r if toward_far else 1.0 / r)


def mesh_spec(g, s, th_deg, tR, tL=1.0, thick=False):
    ymin, ymax = y_extent(g, s, th_deg, tR, tL)
    ylo = math.floor(ymin / HB + 1e-9) * HB
    yhi = math.ceil(ymax / HB - 1e-9) * HB
    if thick:                                                       # plate_t_mm runs
        ytop = max(3.0, math.ceil((ymax + 0.8) / 0.25 - 1e-9) * 0.25)
    else:
        ytop = 3.5 if ymax > 2.45 + 1e-9 else 3.0
    nlo, rlo = graded(ylo, toward_far=False)                        # y 0 .. ylo, small cells at ylo
    nb = round((yhi - ylo) / HB)
    nhi, rhi = graded(ytop - yhi, toward_far=True)                  # yhi .. ytop
    grading = f'(({ylo:.4g} {nlo} {rlo:.12g}) ({yhi - ylo:.4g} {nb} 1) ({ytop - yhi:.4g} {nhi} {rhi:.12g}))'
    return dict(ymin=ymin, ymax=ymax, ylo=ylo, yhi=yhi, ytop=ytop, ny=nlo + nb + nhi, grading=grading)


# ----------------------------------------------------------------------------------------------- case edits
def sub1(path, pat, rep, flags=re.M):
    t = open(path).read()
    t2, k = re.subn(pat, rep, t, flags=flags)
    if k != 1:
        raise SystemExit(f'{path}: expected 1 match for {pat!r}, got {k}')
    open(path, 'w').write(t2)


def check_source(S):
    F = open(f'{S}/system/fvSolution').read()
    for k in [r'HS_model rayTracing;', r'HS_fresnelEpsilon 0.45;', r'HS_a 0.3e-3;', r'HS_velocity 0.06666667;',
              r'HS_lg 0.0025;', r'tshift 0.375;', r'Y_R 0.01125;', r'focY\s+0.1602e-1;', r'solidMode yes;']:
        if not re.search('^' + k, F, re.M):
            raise SystemExit(f"SOURCE CHECK FAILED: '{k}' not in fvSolution")
    if not re.search(r'hex \(0 1 2 3 4 5 6 7\) \(90 46 450\)', open(f'{S}/system/blockMeshDict').read()):
        raise SystemExit('SOURCE CHECK FAILED: not the fx90 mesh')
    for f in ('constant/polyMesh/owner', 'constant/physicalProperties.metalB', '0/alpha.metalB', '0/alpha.phase1'):
        if not os.path.exists(f'{S}/{f}'):
            raise SystemExit(f'SOURCE CHECK FAILED: no {f}')
    for f in ('U', 'Temperature', 'p_rgh'):
        if not re.search(r'^internalField\s+uniform', open(f'{S}/0/{f}').read(), re.M):
            raise SystemExit(f'SOURCE CHECK FAILED: 0/{f} not uniform (not a t = 0 state)')
    for f in ('constant/phaseProperties', 'constant/physicalProperties.metalB'):
        if re.search(r'^\s*(dsigmadTModel|sahooCoeffs)', open(f'{S}/{f}').read(), re.M):
            raise SystemExit('SOURCE CHECK FAILED: already has a dsigmadT model')
    print(f'source OK: {S}')


def mesh_faces(C):
    p = read_points(f'{C}/constant/polyMesh/points')
    bm = open(f'{C}/system/blockMeshDict').read()
    nx, ny, nz = map(int, re.search(r'hex \(0 1 2 3 4 5 6 7\) \((\d+) (\d+) (\d+)\)', bm).groups())
    assert len(p) == (nx + 1) * (ny + 1) * (nz + 1), 'points count does not match the block'
    xf = p[:nx + 1, 0] * 1e3
    yf = p[:(nx + 1) * (ny + 1):nx + 1, 1] * 1e3
    assert np.all(np.diff(xf) > 0) and np.all(np.diff(yf) > 0), 'unexpected point order'
    assert np.allclose(p[nx, 1], p[0, 1]) and np.allclose(p[nx + 1, 0], p[0, 0]), 'unexpected point order'
    return xf, yf, nx, ny, nz


def run_env(H, C, cmd, log):
    r = subprocess.run(['bash', '-c', f'source "{H}/etc/env.sh" >/dev/null 2>&1; cd "{C}" && {cmd} > {log} 2>&1'])
    if r.returncode:
        print(open(f'{C}/{log}').read()[-3000:])
        raise SystemExit(f'{cmd} failed in {C}')


def build(S, R, H, row, eps):
    ID = row['run_id']
    P = int(round(float(row['HS_Q_W'])))
    V = row['HS_velocity_m_s']
    TE = row['end_time_s']
    FOC = float(row['focY_m'])
    g, s, th = float(row['gap_mm']), float(row['step_mm']), float(row['plate_angle_deg'])
    dp = row['plates'].startswith('CR3/DP')
    PL = 'CRDP' if dp else 'CRCR'
    pt = (row.get('plate_t_mm') or '').strip()
    thick = bool(pt)
    tL, tR = (float(pt), float(pt)) if thick else (1.0, 1.2 if dp else 1.0)
    N = f'doe_{ID}_P{P}_{PL}_fx90' + ('' if eps is None or abs(eps - 0.45) < 1e-9 else f'_e{round(eps * 100):03d}')
    C = f'{R}/{N}'
    if os.path.exists(C):
        print(f'{C} exists, skipped'); return
    os.makedirs(C)
    for d in ('system', 'constant', '0'):
        shutil.copytree(f'{S}/{d}', f'{C}/{d}')

    # --- mesh
    flat = s == 0 and th == 0 and not thick
    if flat:
        ms = dict(ylo=None, yhi=None, ytop=3.0, ny=46, grading='source fx90')
    else:
        ms = mesh_spec(g, s, th, tR, tL, thick)
        bm = f'{C}/system/blockMeshDict'
        t = open(bm).read()
        t, k1 = re.subn(r'\((-?2\.5) 3 (0|30)\)', lambda m: f'({m.group(1)} {ms["ytop"]:g} {m.group(2)})', t)
        t, k2 = re.subn(r'\(90 46 450\)', f'(90 {ms["ny"]} 450)', t)
        t, k3 = re.subn(r'\(\(1 13 0\.497544883066\) \(1 20 1\) \(1 13 2\.00986892647\)\)', ms['grading'], t)
        if (k1, k2, k3) != (4, 1, 1):
            raise SystemExit(f'blockMeshDict edit failed ({k1}, {k2}, {k3})')
        open(bm, 'w').write(t)
        shutil.rmtree(f'{C}/constant/polyMesh')
        run_env(H, C, 'blockMesh', 'log.blockMesh')
    xf, yf, nx, ny, nz = mesh_faces(C)
    assert ny == ms['ny'], (ny, ms['ny'])

    # --- plates as cell fractions
    fL, fR = fractions(xf, yf, g, s, th, tR, tL)
    a1 = np.clip(fL + fR, 0, 1)
    rewrite_scalar_field(f'{S}/0/alpha.phase1', f'{C}/0/alpha.phase1', np.tile(a1, nz))
    if dp:
        rewrite_scalar_field(f'{S}/0/alpha.metalB', f'{C}/0/alpha.metalB', np.tile(np.minimum(fR, a1), nz))
    else:
        os.remove(f'{C}/0/alpha.metalB'); os.remove(f'{C}/constant/physicalProperties.metalB')
    os.path.exists(f'{C}/system/setFieldsDict') and os.remove(f'{C}/system/setFieldsDict')   # never re-run setFields

    # --- physics (sulphur: optional CSV columns sulphur_A_wt / sulphur_B_wt, blank = 0.015, the stage-1 default)
    sA = float((row.get('sulphur_A_wt') or '').strip() or 0.015)
    sB = float((row.get('sulphur_B_wt') or '').strip() or 0.015)
    with open(f'{C}/constant/phaseProperties', 'a') as f:
        f.write(f'\n// gpuFV DoE stage 1 (make_doe1.py): Sahoo et al. 1988 Fe-S dsigmadT; CR3 sulphur {sA:g} wt%\n'
                'dsigmadTModel   sahoo;\nsahooCoeffs\n{\n    A        4.3e-4;\n    GammaS   1.3e-5;\n'
                f'    k1       3.18e-3;\n    dH       -1.662e5;\n    activity {sA:g};\n}}\n')
    if dp:
        note = ('same as CR3 (user 11-27: DP value unknown)' if sA == sB == 0.015 else
                'set per run (sulphur_B_wt)')
        with open(f'{C}/constant/physicalProperties.metalB', 'a') as f:
            f.write(f'\n// gpuFV DoE stage 1 (make_doe1.py): DP sulphur {sB:g} wt%, {note}.\n'
                    '// Model and the other Sahoo entries default to metal A\'s.\nsahooCoeffs\n{\n'
                    f'    activity {sB:g};\n}}\n')
    fv = f'{C}/system/fvSolution'
    sub1(fv, r'^(\s*HS_Q\s+)[^;]*;', rf'\g<1>{P};')
    sub1(fv, r'^(\s*HS_velocity\s+)[^;]*;', rf'\g<1>{V};')
    sub1(fv, r'^(\s*focY\s+)[^;]*;', rf'\g<1>{FOC:.5g};')
    if eps is not None:
        sub1(fv, r'^(\s*HS_fresnelEpsilon\s+)[^;]*;', rf'\g<1>{eps:g};')
    cd = f'{C}/system/controlDict'
    sub1(cd, r'^(\s*startFrom\s+)[^;]*;.*$', r'\g<1>latestTime;')
    sub1(cd, r'^(\s*startTime\s+)[^;]*;.*$', r'\g<1>0;')
    sub1(cd, r'^(\s*endTime\s+)[^;]*;.*$', rf'\g<1>{TE};')
    sub1(cd, r'^(\s*writeInterval\s+)[^;]*;.*$', r'\g<1>0.01;')
    open(f'{C}/{N}.foam', 'w').close()
    with open(f'{C}/run_window.sh', 'w') as f:
        f.write(f'''#!/bin/bash
# DoE stage 1 case (make_doe1.py). Clean stop: python3 {H}/tools/active_window.py {C} --stop
set -u
cd {C}
echo "start $(date '+%F %T'), latest time $(ls -d [0-9]* 2>/dev/null | sort -g | tail -1)" >> activeWindow.out
python3 -I {H}/tools/active_window.py {C} --margin 0.003 --chunk 0.002 --env {H}/etc/env.sh >> activeWindow.out 2>&1
rc=$?
echo "exit $rc $(date '+%F %T')" >> activeWindow.out
exit $rc
''')
    os.chmod(f'{C}/run_window.sh', 0o755)

    # --- record
    th_r = math.radians(th)
    info = dict(run_id=ID, case=N, source=S, power_W=P, HS_velocity=float(V), endTime=float(TE), focY=FOC,
                fresnelEpsilon=0.45 if eps is None else eps, gap_mm=g, step_mm=s, plate_angle_deg=th, plates=PL,
                plate_t_mm=dict(left=tL, right=tR), sulphur_wt=dict(CR3=sA, DP=sB if dp else None),
                root_opening_mm=round(g + (tL + tR) * math.sin(th_r), 4), mesh=dict(nx=nx, ny=ny, nz=nz,
                cells=nx * ny * nz, **{k: ms[k] for k in ('ylo', 'yhi', 'ytop', 'grading')}),
                metal_volume_mm3_per_mm=round(float(np.sum(a1 * np.outer(np.diff(yf), np.diff(xf)).ravel())), 5),
                metalB_volume_mm3_per_mm=round(float(np.sum(fR * np.outer(np.diff(yf), np.diff(xf)).ravel())), 5)
                if dp else 0.0, csv_mesh=row['mesh'])
    json.dump(info, open(f'{C}/doe_case.json', 'w'), indent=1)
    F = open(fv).read()
    print(f'== {N}: {nx}x{ny}x{nz} = {nx * ny * nz} cells (source 1863000), y band {ms["ylo"]}-{ms["yhi"]}, '
          f'top {ms["ytop"]}; root opening {info["root_opening_mm"]} mm; metal {info["metal_volume_mm3_per_mm"]} '
          f'mm3/mm, B {info["metalB_volume_mm3_per_mm"]}')
    print('   ' + ' '.join(re.findall(r'^\s*((?:HS_Q|HS_velocity|HS_fresnelEpsilon|focY)\s+[^;]*;)', F, re.M)).replace('\t', ' '),
          '| endTime', TE)


def self_check(S):
    """Flat 0.05 mm gap CR3/DP on the source mesh: the fractions must equal setFields' 0/1 except in cells the
    box faces cut (DP bottom y 2.2 is inside a graded cell)."""
    xf, yf, nx, ny, nz = mesh_faces(S)
    fL, fR = fractions(xf, yf, 0.05, 0.0, 0.0, 1.2)
    a1 = np.tile(np.clip(fL + fR, 0, 1), nz)
    src1 = read_scalar_field(f'{S}/0/alpha.phase1')
    srcB = read_scalar_field(f'{S}/0/alpha.metalB')
    for name, mine, src in (('alpha.phase1', a1, src1), ('alpha.metalB', np.tile(fR, nz), srcB)):
        d = np.abs(mine - src)
        cut = (mine > 0) & (mine < 1)
        print(f'{name}: cells {src.size}, differ {int((d > 1e-9).sum())}, of which cut cells {int(((d > 1e-9) & cut).sum())},'
              f' max diff outside cut cells {float(d[~cut].max()) if (~cut).any() else 0:.3g};'
              f' cut-cell fractions {sorted(set(np.round(mine[cut], 3)))[:6]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('runs', nargs='?'); ap.add_argument('root', nargs='?')
    ap.add_argument('ids', nargs='*')
    ap.add_argument('--eps', type=float); ap.add_argument('--csv', default=f'{HERE}/runs_stage1X.csv')
    ap.add_argument('--check-source', action='store_true')
    a = ap.parse_args()
    S = os.path.realpath(a.source)
    check_source(S)
    if a.check_source:
        self_check(S); return
    R, H = os.path.realpath(a.runs), os.path.realpath(a.root)
    rows = {r['run_id']: r for r in csv.DictReader(open(a.csv, encoding='utf-8'))}
    for ID in a.ids or list(rows):
        if ID not in rows:
            raise SystemExit(f'unknown run id {ID}')
        build(S, R, H, rows[ID], a.eps)


if __name__ == '__main__':
    main()
