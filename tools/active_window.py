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
import argparse, glob, math, os, re, shlex, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.expanduser("~/gpuFV/etc/env.sh")
Q = shlex.quote  # every path that goes into a bash command: case names may hold ( ) spaces & ; ' ...


def sh(cmd, cwd, log=None):
    with open(log, "a") if log else open(os.devnull, "w") as f:
        r = subprocess.run(["bash", "-c", f"source {Q(ENV)} >/dev/null 2>&1; {cmd}"], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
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


def begin_time(case, t):
    """The time OpenFOAM counts write times from: they are beginTime + n*writeInterval (Time.C). beginTime of
    controlDict, else of <t>/uniform/time, else the case's first time (OpenFOAM's order)."""
    for p in (f"{case}/system/controlDict", f"{case}/{t}/uniform/time"):
        if os.path.isfile(p):
            b = entry(open(p).read(), "beginTime")
            try:
                return float(b)
            except (TypeError, ValueError):
                pass
    return float(times(case)[0])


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


RUN = "gpuFVRun -case . -solver beamWeldFoam"


def request_stop(W, mode):
    """The stop flag for the driver; 'now' also sends gpuFV's stop (write) command to the running segment or
    full case (activeWindow/current names it)."""
    open(f"{W}/stop", "w").write(mode + "\n")
    cur = f"{W}/current"
    if mode != "now" or not os.path.isfile(cur):
        print(f"stop requested ({mode})"); return
    run_dir = open(cur).read().strip()
    cmd = f"{run_dir}/gpuFV/commands.jsonl"
    if not os.path.isdir(os.path.dirname(cmd)):
        print(f"stop requested; {cmd} not there yet: the driver stops after the running step"); return
    with open(cmd, "a") as f:
        f.write('{"id":"aw-stop-%d","command":"stop","args":{"write":true}}\n' % int(time.time() * 1000))
    print(f"stop requested: stop (write) sent to {run_dir}")


def other_drivers(F):
    """PIDs of other drivers running for case F, found by their command line (drivers before da1d1b7 wrote no
    driver.pid, and a PID left in a stale driver.pid can belong to an unrelated process by now)."""
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            args = open(f"/proc/{d}/cmdline", "rb").read().decode(errors="replace").split("\0")
            cwd = os.readlink(f"/proc/{d}/cwd")
        except OSError:
            continue
        if (any(x.endswith("active_window.py") for x in args) and not {"--stop", "--dry-run"} & set(args)
                and any(os.path.abspath(os.path.join(cwd, x)) == F for x in args if x and not x.startswith("-"))):
            pids.append(int(d))
    return pids


def main():
    global ENV
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--margin", type=float, default=0.004)
    ap.add_argument("--chunk", type=float, default=0.003)
    ap.add_argument("--env", default=os.path.expanduser("~/gpuFV/etc/env.sh"))
    ap.add_argument("--cool-write", type=float, default=0.0,
                    help="writeInterval once the full plate runs past laser off + --cool-after (0: unchanged)")
    ap.add_argument("--cool-after", type=float, default=0.05,
                    help="the cooling writeInterval starts at the case's first write time at or after laser off + "
                         "this; the interval itself is --cool-write adjusted so that endTime is a write time")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop", action="store_true",
                    help="ask the running driver to stop: the running segment (or the full case) stops at the next "
                         "step and writes, its writes are grown back, the driver exits")
    ap.add_argument("--after-segment", action="store_true",
                    help="with --stop: let the running segment reach its planned end first")
    a = ap.parse_args()
    ENV = a.env
    F = os.path.abspath(a.case)
    if re.search(r"""[\s'"]""", F):
        raise SystemExit(f"case path {F!r} has a space or a quote: OpenFOAM cannot use it (fileName::stripInvalid); "
                         "rename the folder")
    W = f"{F}/activeWindow"
    os.makedirs(W, exist_ok=True)
    log = f"{W}/log.activeWindow"
    if a.stop:
        request_stop(W, "segment" if a.after_segment else "now")
        return
    say0 = lambda s: (print(s, flush=True), open(log, "a").write(time.strftime("%H:%M:%S ") + s + "\n"))
    pidf = f"{W}/driver.pid"
    if not a.dry_run:
        running = other_drivers(F)
        if running:
            raise SystemExit(f"a driver already runs for {F} (PID {' '.join(map(str, running))})")
        # no driver runs: a stop flag left by a killed driver (or a --stop sent with no driver) would end this one
        if os.path.isfile(f"{W}/stop"):
            os.remove(f"{W}/stop")
            say0("leftover stop flag removed (no driver was running)")
        open(pidf, "w").write(f"{os.getpid()}\n")
    # the case's own copy of the gpuFV binaries, as run.sh: made on first use from the current build
    global RUN
    snap = f"{F}/gpufv-binaries"
    if not a.dry_run and not os.access(f"{snap}/bin/gpuFVRun", os.X_OK):
        qs = Q(snap)
        sh(f'mkdir -p {qs}/bin {qs}/lib && cp -a "$GPUFV_APPBIN/gpuFVRun" {qs}/bin/ && cp -a "$GPUFV_LIBBIN/." '
           f'{qs}/lib/ && git -C "$GPUFV_ROOT" log -1 --format="%h %s" > {qs}/commit.txt', F)
        say0(f"binaries snapshot {snap}: {open(f'{snap}/commit.txt').read().strip()}")
    # -writeAtEnd: a run whose endTime is off the write times writes its last step (gpuFV from 2026-11-12;
    # older snapshots accept the flag and write only at a step limit)
    RUN = (f'LD_LIBRARY_PATH={Q(snap + "/lib")}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}" {Q(snap + "/bin/gpuFVRun")} '
           f'-case . -solver beamWeldFoam -writeAtEnd')
    nzF = int(re.search(r"\(\s*\d+\s+\d+\s+(\d+)\s*\)\s*simpleGrading", open(f"{F}/system/blockMeshDict").read()).group(1))
    fmt = entry(open(f"{F}/system/controlDict").read(), "writeFormat") or "binary"

    def grow_back(wc, src, t, wts, sync):
        """A segment's writes grown back to the full plate (the uncomputed slabs from src: the segment's start
        values): all now (sync), or the latest now (the next segment starts from it) and the others in the
        background while the next segment runs."""
        def back(wt):
            return (f"python3 -I {Q(HERE + '/window_grow.py')} {Q(wc)} {wt} {Q(src)} {t} {nzF} {Q(F)} {Q(wc + '/C')} "
                    f">> {Q(log)} 2>&1"
                    + (f" && (cd {Q(F)} && foamFormatConvert -time {wt} > {Q(W + '/log.convertBack')} 2>&1)"
                       if fmt != "ascii" else "")
                    + f" && rm -rf {Q(wc + '/' + wt)}")
        if sync:
            for wt in wts:
                sh(back(wt), W)
            shutil.rmtree(src, ignore_errors=True)
            say0(f"{os.path.basename(wc)}: all {len(wts)} writes grown to {F}")
            return
        sh(back(wts[-1]), W)
        rest = " && ".join(back(wt) for wt in wts[:-1])
        bg = f"{W}/grow_{t}.sh"
        msg = f"{os.path.basename(wc)}: all {len(wts)} writes grown"
        open(bg, "w").write(f"source {Q(ENV)} >/dev/null 2>&1\n" + (rest + " && " if rest else "")
                            + f"rm -rf {Q(src)} && echo {Q(msg)} >> {Q(log)}\n")
        subprocess.Popen(["nice", "-n", "10", "bash", bg], cwd=W, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        say0(f"{os.path.basename(wc)}: latest write {wts[-1]} grown to {F}; {len(wts) - 1} more in the background")

    def stop_request():
        p = f"{W}/stop"
        return open(p).read().strip() or "now" if os.path.isfile(p) else None

    def done(why):
        for p in (f"{W}/stop", f"{W}/current", pidf):
            if os.path.isfile(p):
                os.remove(p)
        if why:
            say0(why)

    def run_solver(cmd, cwd):
        """gpuFVRun in cwd. If it fails, the failure is logged and the driver's files (driver.pid, current, stop)
        are removed before the driver exits: nothing is left that says a driver still runs."""
        try:
            sh(cmd, cwd)
        except SystemExit as e:
            done(f"solver failed: {e}")
            raise

    # writes of an interrupted segment (driver killed) not yet grown back: grow them first; of the last such
    # segment only the latest now (the next segment starts from it), the others in the background, as at a segment end
    if not a.dry_run:
        latest = float(times(F)[-1])
        todo = []
        for wc in sorted(glob.glob(glob.escape(W) + "/w_*"), key=lambda p: float(p.rsplit("w_", 1)[1])):
            t0w = wc.rsplit("w_", 1)[1]
            left = [wt for wt in times(wc) if float(wt) > max(float(t0w), latest)]
            if left and os.path.isdir(f"{W}/src_{t0w}"):
                todo.append((wc, t0w, left))
        for i, (wc, t0w, left) in enumerate(todo):
            say0(f"{os.path.basename(wc)}: {len(left)} writes not grown back yet (interrupted): growing them")
            grow_back(wc, f"{W}/src_{t0w}", t0w, left, sync=i < len(todo) - 1)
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
            done(f"endTime reached ({t})") if not a.dry_run else say(f"endTime reached ({t})")
            return
        if not a.dry_run and stop_request():
            done(f"stopped on request at t = {t} (before the next segment)")
            return
        zb = lg + v * min(tt, t_off)
        nw = min(nz, math.ceil((zb + a.margin + a.chunk) / dz - 1e-9))
        if nw >= nz:
            cdp = f"{F}/system/controlDict"
            # the case's own writeInterval: activeWindow/writeInterval.orig keeps it while the cooling one is in
            # controlDict (a driver killed while cooling leaves the file: the value is put back here)
            origf = f"{W}/writeInterval.orig"
            wi0 = open(origf).read().strip() if os.path.isfile(origf) else entry(open(cdp).read(), "writeInterval")
            if os.path.isfile(origf) and not a.dry_run:
                set_entries(cdp, writeInterval=wi0)
                os.remove(origf)
                say(f"writeInterval {wi0} s put back (left at the cooling value by an interrupted driver)")
            # write times are beginTime + n*writeInterval (OpenFOAM's Time): the switch to the cooling interval is
            # moved to the case's next write time, so the run up to it ends on a write, and the cooling interval
            # divides endTime - beginTime, so endTime is a write time too. A run that ends off a write time loses
            # everything after its last write.
            t0g = begin_time(F, times(F)[-1])
            t_cool = end
            if a.cool_write:
                if wi0 is None:
                    raise SystemExit(f"{cdp}: no writeInterval (needed for --cool-write)")
                wi = float(wi0)
                t_cool = min(end, t0g + math.ceil((t_off + a.cool_after - t0g) / wi - 1e-9) * wi)
            cooling = bool(a.cool_write) and tt >= t_cool * (1 - 1e-12)
            stop = end if cooling else min(end, t_cool)
            say(f"t = {t}: the window would reach the plate's end: the full case runs to {stop:.10g} s")
            if a.dry_run:
                if stop >= end:
                    return
                sim = stop; continue
            if cooling:
                k = max(1, round((end - t0g) / a.cool_write))
                wic = f"{(end - t0g) / k:.10g}"
                open(origf, "w").write(wi0 + "\n")
                set_entries(cdp, writeInterval=wic)
                say(f"cooling: writeInterval {wic} s")
            set_entries(cdp, startFrom="latestTime", endTime=f"{stop:.10g}")
            open(f"{W}/current", "w").write(F + "\n")
            try:
                run_solver(f"{RUN} >> log.gpuFVRun 2>&1", F)
            finally:
                # the case's own endTime and writeInterval back, also when the solver failed
                set_entries(cdp, endTime=f"{end:.10g}", **({"writeInterval": wi0} if cooling else {}))
                if os.path.isfile(origf):
                    os.remove(origf)
            last = times(F)[-1]
            if stop_request():
                done(f"stopped on request at t = {last}")
                return
            if float(last) < stop * (1 - 1e-9):
                done(f"ended early at t = {last}: the run to {stop:.10g} s kept no later write and no stop was "
                     f"requested through the driver ({stop:.10g} s is not a write time, or see {F}/log.gpuFVRun)")
                return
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
        for c in glob.glob(glob.escape(f"{src}/{t}") + "/C*"):
            shutil.move(c, f"{src}/{os.path.basename(c)}")
        # the window case
        wc = f"{W}/w_{t}"
        shutil.rmtree(wc, ignore_errors=True)
        sh(f"python3 -I {Q(HERE + '/window_grow.py')} {Q(src)} {t} {Q(src)} {t} {nw} {Q(wc)} {Q(src + '/C')} "
           f">> {Q(log)} 2>&1", W)
        set_entries(f"{wc}/system/controlDict", startFrom="latestTime", endTime=f"{t_seg:.10g}", writeFormat="ascii")
        sh("blockMesh > log.blockMesh 2>&1", wc)
        sh(f"postProcess -func writeCellCentres -time {t} > log.cc 2>&1", wc)
        for c in glob.glob(glob.escape(f"{wc}/{t}") + "/C*"):
            shutil.move(c, f"{wc}/{os.path.basename(c)}")
        open(f"{W}/current", "w").write(wc + "\n")
        t0 = time.time()
        run_solver(f"{RUN} > log.gpuFVRun 2>&1", wc)
        steps = sum(1 for l in open(f"{wc}/log.gpuFVRun") if l.startswith("Time = "))
        say(f"segment {seg}: {steps} steps in {time.time()-t0:.0f} s")
        wts = [wt for wt in times(wc) if float(wt) > tt]
        if not wts:
            raise SystemExit(f"segment {seg} wrote nothing (see {wc}/log.gpuFVRun)")
        early = float(wts[-1]) < t_seg * (1 - 1e-9)       # stopped before its end: by --stop or from outside
        mode = stop_request()
        if early or mode:
            grow_back(wc, src, t, wts, sync=True)
            done(f"stopped on request at t = {wts[-1]}" if mode else
                 f"ended early at t = {wts[-1]}: segment {seg} did not reach {t_seg:.10g} s and no stop was "
                 f"requested through the driver (see {wc}/log.gpuFVRun)")
            return
        # the last segment (to endTime): all writes before the driver exits
        grow_back(wc, src, t, wts, sync=t_seg >= end * (1 - 1e-12))


if __name__ == "__main__":
    main()
