#!/usr/bin/env python3
"""Compare OpenFOAM fields (ASCII) of two time directories.

    compare_fields.py <dirA> <dirB> <field>... [--tolerance t] [--label text]
                      [--field-scale]

For each field: the largest difference of the internal values relative to
the largest magnitude in dirA, and the same for the boundary values listed
as nonuniform "value" entries. With --field-scale a patch's differences are
relative to the larger of its own and the internal values' magnitudes (so
patches whose values are all near zero, e.g. 1e-60, are measured against
the field's scale). Exits 1 if any relative difference exceeds the
tolerance or a field is missing.
"""

import re
import sys


def read_lists(path):
    """internalField and patch value lists, as lists of float tuples"""
    with open(path) as f:
        text = f.read()
    lists = {}

    def parse(kind_and_data, key):
        m = re.match(r"\s*(uniform|nonuniform)\s+(.*)", kind_and_data, re.S)
        if not m:
            return
        if m.group(1) == "uniform":
            v = m.group(2).split(";")[0].strip()
            lists[key] = [tuple(float(x) for x in v.strip("()").split())]
            return
        body = m.group(2)
        m2 = re.match(r"List<\w+>\s*(\d+)\s*\((.*)", body, re.S)
        if not m2:
            m2 = re.match(r"List<\w+>\s*(\d+)\s*\{(.*)", body, re.S)
            if m2:
                n = int(m2.group(1))
                v = m2.group(2).split("}")[0]
                lists[key] = [tuple(float(x) for x in v.strip("()").split())]*n
            return
        n = int(m2.group(1))
        rest = m2.group(2)
        vals = []
        if rest.lstrip().startswith("("):
            for t in re.finditer(r"\(([^()]*)\)", rest):
                vals.append(tuple(float(x) for x in t.group(1).split()))
                if len(vals) == n:
                    break
        else:
            for x in rest.split()[:n]:
                vals.append((float(x),))
        lists[key] = vals

    i = text.find("internalField")
    if i >= 0:
        parse(text[i + len("internalField"):], "internal")
    for m in re.finditer(r"(\w+)\s*\{[^{}]*?\bvalue\b([^;]*;)", text[text.find("boundaryField"):], re.S):
        parse(m.group(2), "patch " + m.group(1))
    return lists


def main():
    args = sys.argv[1:]
    tol = 1e-8
    label = ""
    if "--tolerance" in args:
        k = args.index("--tolerance")
        tol = float(args[k + 1])
        del args[k:k + 2]
    if "--label" in args:
        k = args.index("--label")
        label = args[k + 1]
        del args[k:k + 2]
    field_scale = "--field-scale" in args
    if field_scale:
        args.remove("--field-scale")
    a_dir, b_dir, fields = args[0], args[1], args[2:]

    ok = True
    print("compare_fields" + (f" ({label})" if label else "") + f": {b_dir} vs {a_dir}")
    for name in fields:
        try:
            a = read_lists(f"{a_dir}/{name}")
            b = read_lists(f"{b_dir}/{name}")
        except OSError as e:
            print(f"  {name}: missing ({e})")
            ok = False
            continue
        for key in a:
            if key not in b or len(a[key]) != len(b[key]):
                print(f"  {name} {key}: missing or different size")
                ok = False
                continue
            ref = max((abs(x) for v in a[key] for x in v), default=0.0)
            if field_scale and key != "internal" and "internal" in a:
                ref = max(ref, max((abs(x) for v in a["internal"] for x in v),
                                   default=0.0))
            diff = max((abs(x - y) for va, vb in zip(a[key], b[key])
                        for x, y in zip(va, vb)), default=0.0)
            rel = diff/ref if ref > 0 else diff
            flag = "ok" if rel <= tol else "FAIL"
            if rel > tol:
                ok = False
            print(f"  {name:4s} {key:22s} n={len(a[key]):6d} max|ref|={ref:.6e}"
                  f" max|diff|={diff:.3e} rel={rel:.3e}  {flag}")
    print("compare_fields: " + ("PASSED" if ok else "FAILED")
          + f" (tolerance {tol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
