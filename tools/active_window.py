#!/usr/bin/env python3
"""Run a gpuFV beamWeldFoam case with an active window along z (plan S3, docs/plan-active-region.md).

The plate ahead of the beam is not computed until the heat can reach it: each segment runs a copy of the case cut
at z_w = (beam centre + margin + chunk); the cut face joins the z-end patch (frontAndBack), as the plate's end. When
the beam centre gets within `margin` of z_w the segment stops, its writes are grown back to the full plate (the
uncomputed slabs keep the segment's starting values: nothing reached them) and the next, longer window starts from
the full case's latest time. After the laser is off the window stays to endTime (solid mode, if on, takes over).
Single-block blockMesh cases with the beam moving to +z (HS_velocity > 0) only.

    active_window.py <case> [--margin 0.004] [--chunk 0.003] [--env ~/gpuFV/etc/env.sh] [--dry-run]

Work files: <case>/activeWindow/ (src: the full case's start time in ASCII; w<n>: the window cases). Writes go to
<case>/<time> in the case's own writeFormat.
"""
import argparse, glob, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.expanduser("~/gpuFV/etc/env.sh")


def sh(cmd, cwd, log=None):
    with open(log, "a") if log else open(os.devnull, "w") as f:
        r = subprocess.run(["bash", "-c", f"source {ENV} >/dev/null 2>&1; {cmd}"], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd} in {cwd}" + (f" (see {log})" if log else ""))


def entry(txt, key):
    m = re.search(rf"^\s*{re.escape(key)}\s+([^;]+);", txt, re.M)
    return m.group(1).strip() if m else None


def times(case):
    return sorted((d for d in os.listdir(case) if re.fullmatch(r"[0-9.e+-]+", d) and os.path.isdir(f"{case}/{d}")), key=float)


def set_entries(path, **kv):
    txt = open(path).read()
    for k, v in kv.items():
        txt, n = re.subn(rf"^(\s*{k}\s+)[^;]+;", rf"\g<1>{v};", txt, flags=re.M)
        if not n:
            raise SystemExit(f"{path}: no {k}")
    open(path, "w").write(txt)


def laser_off(fvs, end):
    prof = re.search(r"HS_Q_profile\s+table\s*\((.*?)\)\s*;", fvs, re.S)
    if prof:
        pts = [tuple(map(float, p)) for p in re.findall(r"\(\s*([-\d.e+]+)\s+([-\d.e+]+)\s*\)", prof.group(1))]
        if pts and pts[-1][1] <= 0:
            i = len(pts) - 1
            while i > 0 and pts[i - 1][1] <= 0:
                i -= 1
            return pts[i][0]
        return end
    q, rate, ts = (float(entry(fvs, k) or 0) for k in ("HS_Q", "Q_ramp_rate", "tshift"))
    return ts + q / rate if rate > 0 else end


def main():
    global ENV
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--margin", type=float, default=0.004)
    ap.add_argument("--chunk", type=float, default=0.003)
    ap.add_argument("--env", default=os.path.expanduser("~/gpuFV/etc/env.sh"))
    ap.add_argument("--cool-write", type=float, default=0.0,
                    help="writeInterval once the full plate runs past laser off + --cool-after (0: unchanged)")
    ap.add_argument("--cool-after", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ENV = a.env
    F = os.path.abspath(a.case)
    W = f"{F}/activeWindow"
    os.makedirs(W, exist_ok=True)
    log = f"{W}/log.activeWindow"
    cd, fvs, bmd = (open(f"{F}/system/{n}").read() for n in ("controlDict", "fvSolution", "blockMeshDict"))
    end = float(entry(cd, "endTime"))
    lg, v = float(entry(fvs, "HS_lg")), float(entry(fvs, "HS_velocity"))
    t_off = min(laser_off(fvs, end), end)
    nz = int(re.search(r"\(\s*\d+\s+\d+\s+(\d+)\s*\)\s*simpleGrading", bmd).group(1))
    conv = float(entry(bmd, "convertToMeters") or 1)
    verts = re.search(r"vertices\s*\((.*?)\n\s*\);", bmd, re.S).group(1)
    zmax = max(float(z) for z in re.findall(r"\(\s*[-\d.e+]+\s+[-\d.e+]+\s+([-\d.e+]+)\s*\)", verts)) * conv
    dz = zmax / nz
    assert v > 0, "the beam must move to +z"
    say = lambda s: (print(s, flush=True), open(log, "a").write(time.strftime("%H:%M:%S ") + s + "\n"))
    say(f"case {F}: {nz} slabs of {dz*1e6:.1f} um to z {zmax*1e3:.3f} mm; beam z = {lg*1e3:.3f} mm + {v} m/s * t, "
        f"laser off {t_off:.6g} s, endTime {end:.6g} s; margin {a.margin*1e3:.2f} mm, chunk {a.chunk*1e3:.2f} mm")
    seg, sim = 0, None
    while True:
        t = times(F)[-1] if sim is None else f"{sim:.10g}"
        tt = float(t)
        if tt >= end * (1 - 1e-12):
            say(f"endTime reached ({t})"); return
        zb = lg + v * min(tt, t_off)
        nw = min(nz, math.ceil((zb + a.margin + a.chunk) / dz - 1e-9))
        if nw >= nz:
            t_cool = t_off + a.cool_after if a.cool_write else end
            stop = end if tt >= t_cool * (1 - 1e-12) else min(end, t_cool)
            say(f"t = {t}: the window would reach the plate's end: the full case runs to {stop:.10g} s")
            if a.dry_run:
                if stop >= end:
                    return
                sim = stop; continue
            if tt >= t_cool * (1 - 1e-12) and a.cool_write:
                k = max(1, round((end - tt) / a.cool_write))
                set_entries(f"{F}/system/controlDict", writeInterval=f"{(end - tt) / k:.10g}")
                say(f"cooling: writeInterval {(end - tt) / k:.10g} s")
            set_entries(f"{F}/system/controlDict", startFrom="latestTime", endTime=f"{stop:.10g}")
            sh("gpuFVRun -case . -solver beamWeldFoam >> log.gpuFVRun 2>&1", F)
            set_entries(f"{F}/system/controlDict", endTime=f"{end:.10g}")
            continue
        zw = nw * dz
        t_reach = (zw - a.margin - lg) / v                     # beam centre within margin of the window's end
        t_seg = end if t_reach >= t_off else min(t_reach, end)
        if t_seg < end:
            # end on a write time (written; the next segment starts there)
            wi = float(entry(open(f"{F}/system/controlDict").read(), "writeInterval"))
            k = math.floor(t_seg / wi + 1e-9)
            t_seg = k * wi if k * wi > tt + 1e-12 else (math.floor(tt / wi + 1e-9) + 1) * wi
            t_seg = min(t_seg, end)
        seg += 1
        say(f"segment {seg}: t {t} -> {t_seg:.10g} s, window {nw} of {nz} slabs ({nw/nz*100:.0f}%, z to {zw*1e3:.3f} mm), "
            f"beam at {zb*1e3:.3f} mm")
        if a.dry_run:
            if t_seg >= end:
                return
            sim = t_seg                                    # pretend the segment ran
            continue
        # the full case's start time in ASCII, with its cell centres (src: own system/ with writeFormat ascii,
        # constant/ copied: foamFormatConvert would rewrite a linked mesh)
        src = f"{W}/src_{t}"
        shutil.rmtree(src, ignore_errors=True)
        os.makedirs(src)
        shutil.copytree(f"{F}/system", f"{src}/system")
        shutil.copytree(f"{F}/constant", f"{src}/constant")
        shutil.copytree(f"{F}/{t}", f"{src}/{t}")
        set_entries(f"{src}/system/controlDict", writeFormat="ascii")
        sh(f"foamFormatConvert -time {t} > log.convert 2>&1 && postProcess -func writeCellCentres -time {t} > log.cc 2>&1", src)
        for c in glob.glob(f"{src}/{t}/C*"):
            shutil.move(c, f"{src}/{os.path.basename(c)}")
        # the window case
        wc = f"{W}/w_{t}"
        shutil.rmtree(wc, ignore_errors=True)
        sh(f"python3 -I {HERE}/window_grow.py {src} {t} {src} {t} {nw} {wc} {src}/C >> {log} 2>&1", W)
        set_entries(f"{wc}/system/controlDict", startFrom="latestTime", endTime=f"{t_seg:.10g}", writeFormat="ascii")
        sh("blockMesh > log.blockMesh 2>&1", wc)
        sh(f"postProcess -func writeCellCentres -time {t} > log.cc 2>&1", wc)
        for c in glob.glob(f"{wc}/{t}/C*"):
            shutil.move(c, f"{wc}/{os.path.basename(c)}")
        t0 = time.time()
        sh("gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1", wc)
        steps = sum(1 for l in open(f"{wc}/log.gpuFVRun") if l.startswith("Time = "))
        say(f"segment {seg}: {steps} steps in {time.time()-t0:.0f} s")
        # its writes, grown back to the full plate (the uncomputed slabs from src: the segment's start values): the
        # latest now (the next segment starts from it), the others in the background while the next one runs
        fmt = entry(cd, "writeFormat") or "binary"
        wts = [wt for wt in times(wc) if float(wt) > tt]
        if not wts:
            raise SystemExit(f"segment {seg} wrote nothing (see {wc}/log.gpuFVRun)")
        def back(wt):
            return (f"python3 -I {HERE}/window_grow.py {wc} {wt} {src} {t} {nz} {F} {wc}/C >> {log} 2>&1"
                    + (f" && (cd {F} && foamFormatConvert -time {wt} > {W}/log.convertBack.{seg} 2>&1)" if fmt != "ascii" else "")
                    + f" && rm -rf {wc}/{wt}")
        sh(back(wts[-1]), W)
        rest = " && ".join(back(wt) for wt in wts[:-1])
        bg = f"{W}/grow{seg}.sh"
        open(bg, "w").write(f"source {ENV} >/dev/null 2>&1\n" + (rest + " && " if rest else "")
                            + f"rm -rf {src} && echo 'segment {seg}: all {len(wts)} writes grown' >> {log}\n")
        subprocess.Popen(["nice", "-n", "10", "bash", bg], cwd=W, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        say(f"segment {seg}: latest write {wts[-1]} grown to {F}; {len(wts) - 1} more in the background")


if __name__ == "__main__":
    main()
