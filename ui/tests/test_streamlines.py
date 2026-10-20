"""adapter/streamlines.py: interpolation, seeds and the RK4 stream tracer."""

import numpy as np
import pytest

from gpufv_ui.adapter import streamlines as sl
from gpufv_ui.adapter.fields import StructuredGrid


def grid(n=(8, 6, 10), L=(4e-3, 3e-3, 5e-3), xe=None):
    es = [np.linspace(0, L[a], n[a] + 1) for a in range(3)]
    if xe is not None:
        es[0] = np.asarray(xe)
    c = [0.5 * (e[1:] + e[:-1]) for e in es]
    return StructuredGrid(len(c[0]), len(c[1]), len(c[2]), c[0], c[1], c[2], "points", *es)


def cells(g):
    k, j, i = np.unravel_index(np.arange(g.n_cells), (g.nz, g.ny, g.nx))
    return np.stack([np.asarray(g.xc)[i], np.asarray(g.yc)[j], np.asarray(g.zc)[k]], axis=1)


def test_interp_is_exact_for_linear_fields_on_graded_mesh():
    g = grid(xe=[0, 0.2e-3, 0.3e-3, 0.5e-3, 1e-3, 2e-3, 4e-3])
    c = cells(g)
    f = (2 * c[:, 0] + 3 * c[:, 1] - c[:, 2]).reshape(g.nz, g.ny, g.nx)
    ip = sl.Interp(g)
    p = np.array([[0.4e-3, 1.1e-3, 2.2e-3], [1.5e-3, 0.7e-3, 4.0e-3]])
    assert ip(f, p) == pytest.approx(2 * p[:, 0] + 3 * p[:, 1] - p[:, 2], rel=1e-12)


def test_uniform_flow_gives_straight_lines_through_the_box():
    g = grid()
    U = np.tile([0.0, 0.0, 1.0], (g.n_cells, 1))          # 1 m/s along z
    seed = np.array([[2e-3, 1.5e-3, 2.5e-3]])
    L = sl.trace(g, U, seed)
    assert L.n_lines == 1
    v = L.verts
    assert np.allclose(v[:, 0], 2.0) and np.allclose(v[:, 1], 1.5)          # mm, stays on the line
    assert v[:, 2].min() <= 0.3 and v[:, 2].max() >= 4.7                       # both directions, to the walls
    seg = v.reshape(-1, 2, 5)
    assert np.all(seg[:, 1, 4] >= seg[:, 0, 4])                                # tau grows along the flow
    assert v[:, 4].min() < 0 < v[:, 4].max()
    assert L.vmax == pytest.approx(1.0)


def test_rotation_keeps_the_radius():
    g = grid(n=(40, 40, 4), L=(2e-3, 2e-3, 1e-3))
    c = cells(g) - [1e-3, 1e-3, 0]
    U = np.stack([-c[:, 1], c[:, 0], np.zeros(len(c))], axis=1) * 1e3   # solid-body rotation about the centre
    seed = np.array([[1.5e-3, 1.0e-3, 0.5e-3]])
    L = sl.trace(g, U, seed, max_steps=300)
    r = np.hypot(L.verts[:, 0] - 1.0, L.verts[:, 1] - 1.0)
    assert r == pytest.approx(0.5, abs=0.02)


def test_phase_stops_lines_at_the_interface():
    g = grid()
    c = cells(g)
    U = np.tile([0.0, 1.0, 0.0], (g.n_cells, 1))          # along +y
    alpha = (c[:, 1] > 1.5e-3).astype(float)               # metal deeper than y = 1.5 mm, gas above
    seed = np.array([[2e-3, 0.5e-3, 2.5e-3]])
    L = sl.trace(g, U, seed, alpha=alpha, phase="gas")
    assert L.verts[:, 1].max() <= 1.6                       # stopped at the interface (mm)
    assert sl.trace(g, U, seed, alpha=alpha, phase="metal").n_lines == 0


def test_seeds_pick_the_phase_and_the_fast_cells():
    g = grid()
    c = cells(g)
    alpha = (c[:, 1] > 1.5e-3).astype(float)
    speed = np.where(c[:, 2] > 4e-3, 10.0, 1e-9)
    s = sl.seeds(g, 20, speed=speed, alpha=alpha, phase="gas")
    assert len(s) == 20 and np.all(s[:, 1] <= 1.5e-3 + 1e-12)
    assert np.mean(s[:, 2] > 4e-3) > 0.9                    # speed-weighted: nearly all in the fast region
    box = sl.seeds(g, 5, speed=np.ones(g.n_cells), box=([0, 0, 0], [1e-3, 1e-3, 1e-3]))
    assert np.all(box <= 1.25e-3)
    assert len(sl.seeds(g, 5, speed=np.zeros(g.n_cells))) == 0
