#!/usr/bin/env python3
"""Compare two beamWeldFoam states and report melt-pool metrics.

    compare_fields.py REF_TIME_DIR TEST_TIME_DIR --geometry DIR [--json OUT]

REF/TEST_TIME_DIR are reconstructed time directories holding Temperature,
alpha.phase1, epsilon1, U and p_rgh. --geometry is a time directory holding
the cell centres C and volumes Vc (foamPostProcess -func writeCellCentres /
writeCellVolumes). Melt-pool cells are metal (alpha.phase1 > 0.5) with liquid
fraction epsilon1 > 0.5.
"""

import argparse
import json
import os
import sys

import numpy as np

from foamfield import read_internal

FIELDS = ["Temperature", "alpha.phase1", "epsilon1", "U", "p_rgh"]


def melt_pool(state, C, V):
    alpha, eps, T = state["alpha.phase1"], state["epsilon1"], state["Temperature"]
    liquid = (alpha > 0.5) & (eps > 0.5)
    mushy = (alpha > 0.5) & (eps > 0.0) & (eps < 1.0)
    out = {"liquid_cells": int(liquid.sum()),
           "mushy_cells": int(mushy.sum()),
           "liquid_volume_m3": float(V[liquid].sum()),
           "metal_volume_m3": float((alpha*V).sum()),
           "T_max": float(T.max()),
           "T_max_at": [float(x) for x in C[int(T.argmax())]]}
    if liquid.any():
        lc = C[liquid]
        out["extent_min"] = [float(x) for x in lc.min(axis=0)]
        out["extent_max"] = [float(x) for x in lc.max(axis=0)]
        out["extent"] = [float(x) for x in lc.max(axis=0) - lc.min(axis=0)]
    return out


def diff(ref, test, V):
    d = test - ref
    if d.ndim == 2:
        d, ref = np.linalg.norm(d, axis=1), np.linalg.norm(ref, axis=1)
    scale = float(np.abs(ref).max()) or 1.0
    rms_ref = float(np.sqrt((V*ref**2).sum()/V.sum())) or 1.0
    return {"max_abs": float(np.abs(d).max()),
            "max_rel_to_max": float(np.abs(d).max()/scale),
            "rms_rel": float(np.sqrt((V*d**2).sum()/V.sum())/rms_ref),
            "cells_changed": int((d != 0).sum())}


def load(time_dir):
    return {f: read_internal(os.path.join(time_dir, f)) for f in FIELDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--json")
    args = ap.parse_args()

    C = read_internal(os.path.join(args.geometry, "C"))
    # writeCellVolumes names the field Vc in OpenFOAM-13 (V in older versions)
    vname = "Vc" if os.path.exists(os.path.join(args.geometry, "Vc")) else "V"
    V = read_internal(os.path.join(args.geometry, vname))
    ref, test = load(args.ref), load(args.test)
    out = {"ref": args.ref, "test": args.test,
           "diff": {f: diff(ref[f], test[f], V) for f in FIELDS},
           "melt_pool_ref": melt_pool(ref, C, V),
           "melt_pool_test": melt_pool(test, C, V)}
    a, b = out["melt_pool_ref"], out["melt_pool_test"]
    if "extent" in a and "extent" in b:
        out["melt_pool_rel_change"] = {
            "liquid_volume": (b["liquid_volume_m3"] - a["liquid_volume_m3"])
            / a["liquid_volume_m3"],
            "extent": [(y - x)/x if x else 0.0
                       for x, y in zip(a["extent"], b["extent"])],
            "T_max": (b["T_max"] - a["T_max"])/a["T_max"]}
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
