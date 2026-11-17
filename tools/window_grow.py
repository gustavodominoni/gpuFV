#!/usr/bin/env python3
"""Grow an active-window case along z (the plate is computed only up to the window's end; the end face is in the
domain-end patch, frontAndBack). Exact for single-block blockMesh cases (cells and patch faces z slowest).

    window_grow.py <window case> <time> <reference case> <reference time> <new nz> <new case>

- The new case gets the window case's system/ and constant/ (blockMeshDict with nz and the z end changed; blockMesh
  is run by the caller).
- Every ASCII vol field of <time>: the window's values (cells, and patch faces of each patch part) followed by the
  reference's values for the added slabs. The reference is a state of the full plate where the added slabs are
  still untouched (e.g. its first write): there the window approximation says nothing has happened yet.
- Surface fields (phi, ...) are dropped: gpuFV recomputes phi from U at start (its pcorr step).
- rayPaths.vtk (the ray-traced heat source's ray paths) is copied as it is, and the new case's rayPaths.vtk.series
  (ParaView's index of them) is rewritten.
"""
import os, re, shutil, sys

LIST_RE = re.compile(r"nonuniform\s+List<(\w+)>\s*(\d+)\s*\(")
# OpenFOAM's ASCII writer puts a list whose values are all equal as 'N{value}' (e.g. Tmax on the side walls before
# the heat reaches them): expanded on reading into the full form, so it is resized like any other list
COMPACT_RE = re.compile(r"(nonuniform\s+List<\w+>\s*)(\d+)\s*\{\s*([^{}]*?)\s*\}")


def read(path):
    return COMPACT_RE.sub(lambda m: f"{m.group(1)}\n{m.group(2)}\n(\n" + "\n".join([m.group(3)] * int(m.group(2)))
                          + "\n)", open(path).read())


def split_list(txt, start):
    """(values as strings, end index after ')') of the list whose '(' is at txt[start-1]. OpenFOAM's ASCII writer
    puts one value per line: fast path; else a character scan."""
    if txt[start] == "\n":
        e = txt.index("\n)", start)
        body = txt[start:e]
        vals = body.split() if "(" not in body else [l.strip() for l in body.split("\n") if l.strip()]
        return vals, e + 2
    depth, i, vals, cur = 1, start, [], []
    n = len(txt)
    while i < n:
        c = txt[i]
        if c == "(":
            depth += 1
            if depth == 2:
                cur = [i]
        elif c == ")":
            depth -= 1
            if depth == 1:
                vals.append(txt[cur[0]:i + 1])
            elif depth == 0:
                return vals, i + 1
        elif depth == 1 and not c.isspace():
            j = i
            while j < n and not txt[j].isspace() and txt[j] not in "()":
                j += 1
            vals.append(txt[i:j]); i = j; continue
        i += 1
    raise ValueError("unterminated list")


def lists(txt):
    """[(kind, start of 'nonuniform', end, values)] for every nonuniform list in txt, with the enclosing entry name:
    'internalField' or the patch name."""
    out = []
    for m in LIST_RE.finditer(txt):
        vals, end = split_list(txt, m.end())
        if len(vals) != int(m.group(2)):
            raise ValueError(f"list size {len(vals)} != {m.group(2)}")
        head = txt[:m.start()]
        if head.rstrip().endswith("internalField"):
            owner = "internalField"
        else:
            # the innermost open patch block: the last 'name {' with no matching '}' before m
            depth, owner = 0, None
            for tok in re.finditer(r"([A-Za-z_][\w.:-]*)\s*\{|\}", head[head.index("boundaryField"):]):
                if tok.group(0) == "}":
                    depth -= 1
                else:
                    depth += 1
                    if depth == 2:
                        owner = tok.group(1)
        out.append((owner, m.group(1), m.start(), end, vals))
    return out


def grow(win_vals, ref_vals, n_old, n_new, z):
    """Resize along z to n_new slabs: the source's first min(n_old, n_new) slabs, then (growing) the reference's
    slabs [n_old, n_new). z: the source's face (or cell) centre z, which gives the layout: z fastest
    (consecutive values differ in z: rows of n_old) or z slowest (parts, each a run of whole slabs, split where z
    falls back). The reference has NZ_REF slabs."""
    keep = min(n_old, n_new)
    if len(z) > 1 and abs(z[1] - z[0]) > 1e-9:
        rows = len(win_vals) // n_old
        assert rows * n_old == len(win_vals) and rows * NZ_REF == len(ref_vals), (len(win_vals), len(ref_vals))
        out = []
        for r in range(rows):
            out += win_vals[r * n_old:r * n_old + keep] + ref_vals[r * NZ_REF + n_old:r * NZ_REF + n_new]
        return out
    starts = [0] + [i for i in range(1, len(z)) if z[i] < z[i - 1] - 1e-9] + [len(z)]
    parts = len(starts) - 1
    pw, pr = len(win_vals) // parts, len(ref_vals) // parts
    per = pw // n_old
    assert pw * parts == len(win_vals) and per * n_old == pw and per * NZ_REF == pr, (pw, pr, parts)
    out = []
    for p in range(parts):
        out += win_vals[p * pw:p * pw + per * keep] + ref_vals[p * pr + per * n_old:p * pr + per * n_new]
    return out


def last_slab(vals, n_old, z):
    """A reference of NZ_REF slabs made of the source's last slab repeated (for fields the reference lacks: the
    window's last slab is untouched, as the uncomputed slabs, when the margin holds)."""
    if len(z) > 1 and abs(z[1] - z[0]) > 1e-9:
        rows = len(vals) // n_old
        return [vals[r * n_old + n_old - 1] for r in range(rows) for _ in range(NZ_REF)]
    starts = [0] + [i for i in range(1, len(z)) if z[i] < z[i - 1] - 1e-9] + [len(z)]
    parts = len(starts) - 1
    pw = len(vals) // parts
    per = pw // n_old
    out = []
    for p in range(parts):
        out += vals[p * pw + per * (n_old - 1):p * pw + per * n_old] * NZ_REF
    return out


def uniform_of(txt, owner):
    """The uniform value of internalField or of a patch's 'value' in a field file, or None."""
    if owner == "internalField":
        m = re.search(r"internalField\s+uniform\s+([^;]+);", txt)
    else:
        b = txt.index("boundaryField")
        m = re.search(rf"\n\s*{re.escape(owner)}\s*\{{[^}}]*?\bvalue\s+uniform\s+([^;]+);", txt[b:])
    return m.group(1).strip() if m else None


def zs(vals):
    """z of a list of vectors (C's values)."""
    return [float(v.strip("()").split()[2]) for v in vals]


def ray_series(case):
    """rayPaths.vtk.series in the case directory: ParaView's index of the writes' rayPaths.vtk (as gpuFV writes it)."""
    ts = sorted((d for d in os.listdir(case)
                 if re.fullmatch(r"[0-9.e+-]+", d) and os.path.isfile(f"{case}/{d}/rayPaths.vtk")), key=float)
    files = ",\n".join(f'    {{ "name" : "{d}/rayPaths.vtk", "time" : {d} }}' for d in ts)
    open(f"{case}/rayPaths.vtk.series", "w").write(
        '{\n  "file-series-version" : "1.0",\n  "files" : [\n' + files + "\n  ]\n}\n")


def main():
    global NZ_REF
    win, t, ref, tref, nz_new, new = sys.argv[1:7]
    cpath = sys.argv[7] if len(sys.argv) > 7 else None
    nz_new = int(nz_new)
    bmd = read(f"{win}/system/blockMeshDict")
    nz_old = int(re.search(r"\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)\s*simpleGrading", bmd).group(3))
    nz_ref = int(re.search(r"\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)\s*simpleGrading", read(f"{ref}/system/blockMeshDict")).group(3))
    NZ_REF = nz_ref
    assert nz_new != nz_old and (nz_new < nz_old or nz_new <= nz_ref), (nz_old, nz_new, nz_ref)
    verts = re.search(r"vertices\s*\((.*?)\n\s*\);", bmd, re.S).group(1)
    z_old = max(float(z) for z in re.findall(r"\(\s*[-\d.e+]+\s+[-\d.e+]+\s+([-\d.e+]+)\s*\)", verts))
    rverts = re.search(r"vertices\s*\((.*?)\n\s*\);", read(f"{ref}/system/blockMeshDict"), re.S).group(1)
    z_ref = max(float(z) for z in re.findall(r"\(\s*[-\d.e+]+\s+[-\d.e+]+\s+([-\d.e+]+)\s*\)", rverts))
    z_new = z_ref * nz_new / nz_ref                    # from the full plate: no drift over many resizes
    os.makedirs(new, exist_ok=True)
    if not os.path.isdir(f"{new}/system"):
        # a new case: the source's system/ and constant/ (not its mesh), blockMeshDict resized (the caller runs
        # blockMesh); an existing case (e.g. the full plate) is only given the time directory
        for d in ("system", "constant"):
            shutil.copytree(f"{win}/{d}", f"{new}/{d}", dirs_exist_ok=True, ignore=shutil.ignore_patterns("polyMesh"))
        b = re.sub(r"(\(\s*\d+\s+\d+\s+)\d+(\s*\)\s*simpleGrading)", rf"\g<1>{nz_new}\g<2>", bmd)
        b = re.sub(rf"(\(\s*[-\d.e+]+\s+[-\d.e+]+\s+){re.escape(f'{z_old:.10g}')}(\s*\))", rf"\g<1>{z_new:.10g}\g<2>", b)
        open(f"{new}/system/blockMeshDict", "w").write(b)
    os.makedirs(f"{new}/{t}", exist_ok=True)
    if os.path.isdir(f"{win}/{t}/uniform"):
        shutil.copytree(f"{win}/{t}/uniform", f"{new}/{t}/uniform", dirs_exist_ok=True)
    # the source's cell and face centres (postProcess -func writeCellCentres), for each patch's face layout
    if cpath is None:
        cpath = next((p for p in (f"{win}/{t}/C", f"{win}/0/C", f"{win}/constant/C") if os.path.isfile(p)), None)
    if cpath is None:
        sys.exit(f"no C in {win}: run postProcess -func writeCellCentres -time {t} there first")
    Z = {o: zs(v) for o, k, _, _, v in lists(read(cpath))}
    # patches on the z ends only (frontAndBack): their size does not change with nz
    ends = {o for o, z in Z.items() if o != "internalField" and all(abs(v) < 1e-9 or abs(v - z_old * 1e-3) < 1e-9
                                                                     or abs(v - z_old) < 1e-9 for v in z)}
    for name in sorted(os.listdir(f"{win}/{t}")):
        p = f"{win}/{t}/{name}"
        if not os.path.isfile(p):
            continue
        txt = read(p)
        cls = re.search(r"class\s+(\w+);", txt)
        if not cls or not cls.group(1).startswith("vol"):
            continue                                   # surface fields: recomputed by gpuFV
        rp = f"{ref}/{tref}/{name}"
        rtxt = read(rp) if os.path.isfile(rp) and nz_new > nz_old else None
        wl = lists(txt)
        rl = {(o, k): v for o, k, _, _, v in lists(rtxt)} if rtxt else {}
        out, pos = [], 0
        for owner, kind, s, e, vals in wl:
            rv = rl.get((owner, kind)) if nz_new > nz_old else vals    # shrinking: nothing is added
            if rv is None and owner not in ends:
                u = uniform_of(rtxt, owner) if rtxt else None
                if u is not None:                      # a uniform reference value for the added slabs
                    per_slab = len(vals) // nz_old
                    rv = [u] * (per_slab * NZ_REF)
                else:                                  # not in the reference: the window's last slab
                    rv = last_slab(vals, nz_old, Z[owner])
            if owner in ends:
                nv = vals                              # the z-end faces: same size (the source's end face kept)
            else:
                nv = grow(vals, rv, nz_old, nz_new, Z[owner])
            out.append(txt[pos:s] + f"nonuniform List<{kind}> \n{len(nv)}\n(\n" + "\n".join(nv) + "\n)")
            pos = e
        out.append(txt[pos:])
        open(f"{new}/{t}/{name}", "w").write("".join(out))
    # the ray paths of the ray-traced heat source (VTK lines): the window and the plate share coordinates
    if os.path.isfile(f"{win}/{t}/rayPaths.vtk"):
        shutil.copy2(f"{win}/{t}/rayPaths.vtk", f"{new}/{t}/rayPaths.vtk")
        ray_series(new)
    print(f"resized {win} ({nz_old} slabs) -> {new} ({nz_new} slabs, z end {z_new:.10g}) at t = {t}")


NZ_REF = None

if __name__ == "__main__":
    main()
