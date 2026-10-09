#!/usr/bin/env python3
"""1-D Stefan (melting) validation of beamWeldFoam / gpuFV.

THE CASE (cases/stefan1D)
  Slab 0 <= x <= 4 mm, 200 cells (dx = 20 um), one 20 um cell in y and z
  with empty patches topAndBottom / frontAndBack. Single phase:
  alpha.phase1 = 1. Beam off (MELTING HS_Q 0, every other MELTING key
  kept), g = (0 0 0), beta = 0. Metal of EB_3D_coarse (rho 4500, cp 1100,
  kappa 35, L 3.6e5, Tsolidus 1878, Tliquidus 1933: 55 K mushy range,
  kept) with cpsolid = cp and kappasolid = kappa, so cp and kappa are
  constant. T(0) = Tsolidus everywhere (epsilon1 = 0); hotWall (x = 0)
  fixedValue 2233 K = Tliquidus + 300 K; coldWall (x = 4 mm) zeroGradient.
  U noSlip on both walls, p_rgh fixedFluxPressure, closed box with the
  PIMPLE reference pRefCell 0 / pRefValue 0. Fixed deltaT 1e-5 s (liquid
  Fourier number per cell 0.18), endTime 0.04 s, a write every 4 ms, ascii
  with writePrecision 12. CPU run: benchmarks/stefan1D/run_cpu.sh.

ANALYTIC SOLUTIONS
  classic : one-phase Neumann with the melting temperature at mid-mushy
            Tm = (Ts + Tl)/2: s = 2 lam sqrt(a_l t),
            lam exp(lam^2) erf(lam) = St/sqrt(pi), St = cp (Tw - Tm)/L.
            Approximate for a finite mushy range.
  exact   : the similarity solution of the enthalpy model beamWeldFoam
            solves (linear epsilon1(T) between Ts and Tl, constant cp and
            kappa, solid initially at Ts): a liquid region 0 < x < s_l
            (T > Tl) and a mushy region x > s_l with the apparent
            diffusivity a_m = kappa/(rho (cp + L/(Tl - Ts))):
              liquid: T = Tw - (Tw - Tl) erf(x/2sqrt(a_l t))/erf(lam)
              mushy : T = Ts + (Tl - Ts) erfc(x/2sqrt(a_m t))/erfc(mu)
            mu = lam sqrt(a_l/a_m), lam from the flux balance at s_l. The
            epsilon1 = 0.5 front is where T = Tm in the mushy region. Valid
            only for a semi-infinite slab (the erfc tail at x = 4 mm is
            checked) and when cp = cpsolid, kappa = kappasolid, T0 = Ts.
  The numerical front is the x where epsilon1 = 0.5 (linear interpolation
  between cell centres; the hot wall counts as epsilon1 = 1 at x = 0).

USAGE
  stefan.py analyse <runDir>          front table and T-profile errors
  stefan.py compare <runA> <runB>     field-by-field at common times
  stefan.py iterations <log>          "Correcting epsilon1" statistics
  stefan.py gate <cpuRun> <gpuRun>    pass/fail (exit code): fronts within
                                      0.5 % of exact, GPU-CPU |dT| <= 1e-5 K,
                                      |deps| <= 1e-7
Only the Python standard library is needed. Fields must be ascii.
"""

import math
import os
import re
import sys


# ---------------------------------------------------------------- reading

def _strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def read_dict_scalars(path):
    """Top-level 'key value;' scalar entries of a dictionary file."""
    out = {}
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z_0-9.]*)\s+([-+0-9.eE]+)\s*;",
                         _strip_comments(open(path).read()), flags=re.M):
        try:
            out[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    return out


def read_field(path, ncells=None):
    """internalField of an ascii vol field: list of floats or of tuples."""
    text = _strip_comments(open(path).read())
    if "format      binary" in text or re.search(r"format\s+binary", text):
        raise SystemExit(f"{path}: binary field (run foamFormatConvert)")
    i = text.index("internalField")
    j = text.find("boundaryField", i)
    body = text[i + len("internalField"):j].strip()
    if body.startswith("uniform"):
        v = body[len("uniform"):].strip().rstrip(";").strip()
        val = (tuple(float(x) for x in v.strip("()").split())
               if v.startswith("(") else float(v))
        if ncells is None:
            raise SystemExit(f"{path}: uniform field, cell count unknown")
        return [val] * ncells
    m = re.match(r"nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", body)
    if not m:
        raise SystemExit(f"{path}: cannot parse internalField")
    kind, n = m.group(1), int(m.group(2))
    rest = body[m.end():]
    if kind == "scalar":
        vals = [float(x) for x in rest[:rest.rindex(")")].split()[:n]]
    else:
        vals = [tuple(float(x) for x in g.split())
                for g in re.findall(r"\(([^()]*)\)", rest)[:n]]
    if len(vals) != n:
        raise SystemExit(f"{path}: expected {n} values, got {len(vals)}")
    return vals


def read_patch_value(path, patch):
    text = _strip_comments(open(path).read())
    m = re.search(patch + r"\s*\{[^}]*value\s+uniform\s+([-+0-9.eE]+)", text)
    return float(m.group(1)) if m else None


def cell_centres(run):
    """x of the cell centres of the 1-D blockMesh (cells ordered along x)."""
    text = _strip_comments(open(os.path.join(run, "constant/polyMesh/points")).read())
    if re.search(r"format\s+binary", text):
        raise SystemExit("binary points: run foamFormatConvert")
    pts = re.findall(r"\(\s*([-+0-9.eE]+)\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s*\)", text)
    xs = sorted(set(round(float(x), 12) for x in pts))
    return [(xs[i] + xs[i + 1]) / 2 for i in range(len(xs) - 1)]


def time_dirs(run):
    out = []
    for d in os.listdir(run):
        try:
            t = float(d)
        except ValueError:
            continue
        if os.path.isfile(os.path.join(run, d, "Temperature")):
            out.append((t, os.path.join(run, d)))
    return sorted(out)


# ---------------------------------------------------------------- analytic

def bisect(f, a, b, tol=1e-15, it=300):
    fa = f(a)
    for _ in range(it):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
        if b - a < tol * max(1.0, abs(m)):
            break
    return 0.5 * (a + b)


class Neumann:
    def __init__(self, run):
        p = read_dict_scalars(os.path.join(run, "constant/physicalProperties.phase1"))
        self.rho, self.cp, self.k = p["rho"], p["cp"], p["kappa"]
        self.cps, self.ks = p.get("cpsolid", self.cp), p.get("kappasolid", self.k)
        self.Ts, self.Tl, self.L = p["Tsolidus"], p["Tliquidus"], p["LatentHeat"]
        tf = os.path.join(run, "0/Temperature")
        self.Tw = read_patch_value(tf, "hotWall")
        m = re.search(r"internalField\s+uniform\s+([-+0-9.eE]+)", open(tf).read())
        self.T0 = float(m.group(1))
        self.Tm = 0.5 * (self.Ts + self.Tl)
        self.al = self.k / (self.rho * self.cp)
        # classic one-phase
        self.St = self.cp * (self.Tw - self.Tm) / self.L
        r = self.St / math.sqrt(math.pi)
        self.lam1 = bisect(lambda l: l * math.exp(l * l) * math.erf(l) - r, 1e-12, 5.0)
        # exact mushy-enthalpy similarity solution
        self.exact_ok = (self.cps == self.cp and self.ks == self.k
                         and abs(self.T0 - self.Ts) < 1e-9 and self.Tl > self.Ts)
        if self.exact_ok:
            dT = self.Tl - self.Ts
            self.am = self.k / (self.rho * (self.cp + self.L / dT))
            q = math.sqrt(self.al / self.am)

            def g(l):
                mu = l * q
                return ((self.Tw - self.Tl) * math.exp(-l * l) / (math.erf(l) * math.sqrt(self.al))
                        - dT * math.exp(-mu * mu) / (math.erfc(mu) * math.sqrt(self.am)))
            self.lam = bisect(g, 1e-9, 5.0)
            self.mu = self.lam * q
            self.xi_half = bisect(lambda x: math.erfc(x) - 0.5 * math.erfc(self.mu),
                                  self.mu, 20.0)

    def s_classic(self, t):
        return 2 * self.lam1 * math.sqrt(self.al * t)

    def T_classic(self, x, t):
        if t <= 0:
            return self.T0
        s = self.s_classic(t)
        if x >= s:
            return self.Tm
        return self.Tw - (self.Tw - self.Tm) * math.erf(x / (2 * math.sqrt(self.al * t))) / math.erf(self.lam1)

    def s_exact(self, t):
        return 2 * self.xi_half * math.sqrt(self.am * t)

    def sl_exact(self, t):
        return 2 * self.lam * math.sqrt(self.al * t)

    def T_exact(self, x, t):
        if t <= 0:
            return self.T0
        if x <= self.sl_exact(t):
            return self.Tw - (self.Tw - self.Tl) * math.erf(x / (2 * math.sqrt(self.al * t))) / math.erf(self.lam)
        return self.Ts + (self.Tl - self.Ts) * math.erfc(x / (2 * math.sqrt(self.am * t))) / math.erfc(self.mu)


# ---------------------------------------------------------------- numerics

def epsilon_of(run, tdir, T, n):
    f = os.path.join(tdir, "epsilon1")
    if os.path.isfile(f):
        return read_field(f, n)
    nm = Neumann(run)
    return [min(max((x - nm.Ts) / (nm.Tl - nm.Ts), 0.0), 1.0) for x in T]


def front(xc, eps, eps_wall=1.0):
    xs, es = [0.0] + list(xc), [eps_wall] + list(eps)
    for i in range(len(es) - 1):
        if es[i] >= 0.5 > es[i + 1]:
            return xs[i] + (es[i] - 0.5) / (es[i] - es[i + 1]) * (xs[i + 1] - xs[i])
    return float("nan")


def load(run, tdir, n):
    T = read_field(os.path.join(tdir, "Temperature"), n)
    eps = epsilon_of(run, tdir, T, n)
    U = read_field(os.path.join(tdir, "U"), n) if os.path.isfile(os.path.join(tdir, "U")) else None
    return T, eps, U


def analyse(run):
    xc = cell_centres(run)
    n = len(xc)
    nm = Neumann(run)
    dx = xc[1] - xc[0]
    print(f"stefan1D: {n} cells, dx = {dx*1e6:.3g} um, L = {(xc[-1]+dx/2)*1e3:.4g} mm")
    print(f"  Ts {nm.Ts:g} K, Tl {nm.Tl:g} K, Tm {nm.Tm:g} K, Tw {nm.Tw:g} K, T0 {nm.T0:g} K")
    print(f"  rho {nm.rho:g}, cp {nm.cp:g} (solid {nm.cps:g}), kappa {nm.k:g} (solid {nm.ks:g}), L {nm.L:g}")
    print(f"  alpha_l = {nm.al:.6g} m2/s, St = {nm.St:.6g}, classic lambda = {nm.lam1:.10f}")
    if nm.exact_ok:
        print(f"  exact (mushy enthalpy): alpha_m = {nm.am:.6g} m2/s, lambda = {nm.lam:.10f},"
              f" mu = {nm.mu:.10f}, xi(eps=0.5) = {nm.xi_half:.10f}")
    else:
        print("  exact mushy solution not applicable (needs cp = cpsolid, kappa = kappasolid, T0 = Ts)")
    hdr = f"{'t [s]':>10} {'s_num [mm]':>12} {'s_classic':>12} {'err_cl %':>9}"
    if nm.exact_ok:
        hdr += f" {'s_exact':>12} {'err_ex %':>9} {'cells':>6}"
    hdr += f" {'max|U| [m/s]':>13}"
    print(hdr)
    last = None
    for t, d in time_dirs(run):
        if t <= 0:
            continue
        T, eps, U = load(run, d, n)
        s = front(xc, eps)
        sc = nm.s_classic(t)
        line = f"{t:10.5g} {s*1e3:12.6f} {sc*1e3:12.6f} {100*(s-sc)/sc:9.3f}"
        if nm.exact_ok:
            se = nm.s_exact(t)
            line += f" {se*1e3:12.6f} {100*(s-se)/se:9.3f} {s/dx:6.1f}"
        umax = max(math.sqrt(sum(c * c for c in u)) for u in U) if U else float("nan")
        line += f" {umax:13.3e}"
        print(line)
        last = (t, T, eps)
    if last is None:
        print("no written times")
        return
    t, T, eps = last
    liq = [k for k in range(n) if xc[k] < nm.s_classic(t)]
    if liq:
        ec = {k: abs(T[k] - nm.T_classic(xc[k], t)) for k in liq}
        i = max(liq, key=lambda k: ec[k])
        print(f"T profile at t = {t:g}: max |T - T_classic| over the classic melt"
              f" (x < {nm.s_classic(t)*1e3:.4g} mm) = {ec[i]:.4g} K at x = {xc[i]*1e3:.4f} mm"
              f" (classic ignores the mushy range)")
    if nm.exact_ok:
        ee = [abs(T[k] - nm.T_exact(xc[k], t)) for k in range(n)]
        i = max(range(n), key=lambda k: ee[k])
        rms = math.sqrt(sum(e * e for e in ee) / n)
        print(f"T profile at t = {t:g}: max |T - T_exact| = {ee[i]:.4g} K at x = {xc[i]*1e3:.4f} mm,"
              f" rms {rms:.4g} K (Tw - Ts = {nm.Tw - nm.Ts:g} K)")
        tail = nm.T_exact(xc[-1], t) - nm.Ts
        print(f"  exact T - Ts at the far end x = {xc[-1]*1e3:.4g} mm: {tail:.3g} K"
              f" (semi-infinite assumption; numerical {T[-1]-nm.Ts:.3g} K)")


def compare(a, b):
    xc = cell_centres(a)
    n = len(xc)
    ta, tb = time_dirs(a), time_dirs(b)
    common = [(t, da, db) for t, da in ta for u, db in tb
              if abs(t - u) <= 1e-9 * max(abs(t), 1e-30) or t == u]
    if not common:
        print("no common times")
        return 1
    print(f"compare {a} vs {b}: {len(common)} common times")
    print(f"{'t [s]':>10} {'max|dT| [K]':>12} {'max|deps|':>11} {'max|dU|':>11}"
          f" {'max|dp_rgh|':>12} {'s_A [mm]':>11} {'s_B [mm]':>11}")
    for t, da, db in common:
        TA, eA, UA = load(a, da, n)
        TB, eB, UB = load(b, db, n)
        dT = max(abs(x - y) for x, y in zip(TA, TB))
        de = max(abs(x - y) for x, y in zip(eA, eB))
        dU = (max(math.sqrt(sum((p - q) ** 2 for p, q in zip(u, v))) for u, v in zip(UA, UB))
              if UA and UB else float("nan"))
        dp = float("nan")
        pa, pb = os.path.join(da, "p_rgh"), os.path.join(db, "p_rgh")
        if os.path.isfile(pa) and os.path.isfile(pb):
            dp = max(abs(x - y) for x, y in zip(read_field(pa, n), read_field(pb, n)))
        print(f"{t:10.5g} {dT:12.4e} {de:11.4e} {dU:11.4e} {dp:12.4e}"
              f" {front(xc, eA)*1e3:11.6f} {front(xc, eB)*1e3:11.6f}")
    return 0


def gate(cpu, gpu, front_tol=0.5, dT_tol=1e-5, deps_tol=1e-7):
    """Pass/fail: both fronts within front_tol % of the exact solution at
    every written time, and the GPU fields within dT_tol K and deps_tol of
    the CPU's."""
    xc = cell_centres(cpu)
    n = len(xc)
    nm = Neumann(cpu)
    if not nm.exact_ok:
        print("gate: the exact mushy solution does not apply to this case")
        return 1
    ok = True
    worst_front = worst_dT = worst_de = 0.0
    tb = dict(time_dirs(gpu))
    count = 0
    for t, da in time_dirs(cpu):
        if t <= 0:
            continue
        db = next((d for u, d in tb.items() if abs(t - u) <= 1e-9 * t), None)
        if db is None:
            print(f"gate: GPU run has no time {t:g}")
            ok = False
            continue
        count += 1
        TA, eA, _ = load(cpu, da, n)
        TB, eB, _ = load(gpu, db, n)
        se = nm.s_exact(t)
        for e in (eA, eB):
            worst_front = max(worst_front, abs(front(xc, e) - se) / se * 100)
        worst_dT = max(worst_dT, max(abs(x - y) for x, y in zip(TA, TB)))
        worst_de = max(worst_de, max(abs(x - y) for x, y in zip(eA, eB)))
    ok = ok and count > 0 and worst_front <= front_tol and worst_dT <= dT_tol \
        and worst_de <= deps_tol
    print(f"gate: {count} times; front vs exact max {worst_front:.3f} % (tol {front_tol}),"
          f" GPU-CPU max|dT| {worst_dT:.3e} K (tol {dT_tol:g}),"
          f" max|deps| {worst_de:.3e} (tol {deps_tol:g})")
    print("stefan gate: " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def iterations(log):
    its = [int(m.group(1)) for m in re.finditer(r"Correcting epsilon1: (\d+) iterations", open(log).read())]
    if not its:
        print("no 'Correcting epsilon1' lines")
        return
    hist = {}
    for k in its:
        hist[k] = hist.get(k, 0) + 1
    print(f"epsilon1 correctors: {len(its)} steps, min {min(its)}, mean {sum(its)/len(its):.2f},"
          f" max {max(its)}")
    print("  distribution (iterations: steps): "
          + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)))


def main(argv):
    if len(argv) >= 3 and argv[1] == "analyse":
        analyse(argv[2])
    elif len(argv) >= 4 and argv[1] == "compare":
        return compare(argv[2], argv[3])
    elif len(argv) >= 4 and argv[1] == "gate":
        return gate(argv[2], argv[3])
    elif len(argv) >= 3 and argv[1] == "iterations":
        iterations(argv[2])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
