"""Vector fields for the arrows (Field preview) and streamlines (3-D view): the volVectorField files of a time
directory plus derived ones.

gradT is fvc::grad(Temperature): it points towards hotter metal. The conductive heat flux runs the other way,
q = -kappa * grad(T) [W/m^2], with kappa the mixture conductivity beamWeldFoam writes (updateProperties.C: solid /
liquid metal and gas blended by epsilon1 and alpha); it is offered when gradT and kappa are both written."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .fields import read_field

HEAT_FLUX = "heat flux −κ∇T"
UNITS = {"U": "m/s", "gradT": "K/m", "gradTSol": "K/m", HEAT_FLUX: "W/m²"}


def vector_files(time_dir: Path) -> list[str]:
    """volVectorField files of a time directory (header sniffed)."""
    out = []
    try:
        names = sorted(e.name for e in time_dir.iterdir() if e.is_file() and not e.name.endswith(".gz"))
    except OSError:
        return out
    for n in names:
        try:
            with open(time_dir / n, "rb") as f:
                if b"volVectorField" in f.read(1024):
                    out.append(n)
        except OSError:
            pass
    return out


def vector_choices(time_dir: Path) -> list[str]:
    """The vector files, then the derived vectors their inputs allow (heat flux: gradT and kappa)."""
    out = vector_files(time_dir)
    if "gradT" in out and (time_dir / "kappa").is_file():
        out.append(HEAT_FLUX)
    return out


def unit(name: str) -> str:
    return UNITS.get(name, "")


def _cells3(values: Any, n_cells: int, name: str) -> np.ndarray:
    v = np.asarray(values, float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"{name} is not a vector field")
    if v.shape[0] != n_cells:
        if v.shape[0] != 1:
            raise ValueError(f"{name}: {v.shape[0]} values for {n_cells} cells")
        v = np.broadcast_to(v, (n_cells, 3))      # uniform
    return v


def read_vector(time_dir: Path, name: str, n_cells: int, reader: Callable[[Path], Any] = read_field) -> np.ndarray:
    """(n_cells, 3) of a vector file or a derived vector; reader(path) -> FieldData (e.g. a cached read)."""
    if name == HEAT_FLUX:
        g = _cells3(reader(time_dir / "gradT").values, n_cells, "gradT")
        k = reader(time_dir / "kappa").scalar(n_cells)
        if k.size != n_cells:
            raise ValueError(f"kappa: {k.size} values for {n_cells} cells")
        return -k[:, None] * g
    return _cells3(reader(time_dir / name).values, n_cells, name)
