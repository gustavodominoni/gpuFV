"""adapter/vectors.py: vector choices and the derived heat flux -kappa*grad(T)."""

import numpy as np
import pytest

from gpufv_ui.adapter import vectors

HDR = "FoamFile\n{{\n    format ascii;\n    class {cls};\n    object {name};\n}}\ndimensions [0 0 0 0 0 0 0];\n"


def _vec(path, name, rows):
    body = "\n".join(f"({a} {b} {c})" for a, b, c in rows)
    path.write_text(HDR.format(cls="volVectorField", name=name)
                    + f"internalField nonuniform List<vector> {len(rows)}\n(\n{body}\n);\nboundaryField {{}}\n")


def _sca(path, name, vals):
    body = "\n".join(str(v) for v in vals)
    path.write_text(HDR.format(cls="volScalarField", name=name)
                    + f"internalField nonuniform List<scalar> {len(vals)}\n(\n{body}\n);\nboundaryField {{}}\n")


def test_choices_and_heat_flux(tmp_path):
    _vec(tmp_path / "U", "U", [(1, 0, 0), (0, 1, 0)])
    _vec(tmp_path / "gradT", "gradT", [(100, 0, 0), (0, -50, 2)])
    assert vectors.vector_choices(tmp_path) == ["U", "gradT"]          # no kappa: no heat flux
    _sca(tmp_path / "kappa", "kappa", [20, 40])
    assert vectors.vector_choices(tmp_path) == ["U", "gradT", vectors.HEAT_FLUX]
    q = vectors.read_vector(tmp_path, vectors.HEAT_FLUX, 2)
    assert np.allclose(q, [[-2000, 0, 0], [0, 2000, -80]])               # against the gradient, times kappa
    assert vectors.unit(vectors.HEAT_FLUX) == "W/m²" and vectors.unit("U") == "m/s"
    assert np.allclose(vectors.read_vector(tmp_path, "U", 2), [[1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError):
        vectors.read_vector(tmp_path, "kappa", 2)                        # a scalar is not a vector
