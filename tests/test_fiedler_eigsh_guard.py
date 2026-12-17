"""Regression tests for shifted/guarded Fiedler eigsh, median Fisher v_floor, and README version note."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence

import fissure
from fissure import _stats as fissure_stats
from fissure._stats import fiedler_central_tube_arclength, schaefer_strimmer_fisher_axis


def _make_connected_pair(n_side: int = 85, seed: int = 0):
    rng = np.random.default_rng(seed)
    D = 6
    Xa = rng.standard_normal((n_side, D)).astype(np.float32) * 0.6
    Xb = rng.standard_normal((n_side, D)).astype(np.float32) * 0.6
    Xb[:, 0] += 3.0
    X1 = np.vstack([Xa, Xb])
    X2 = np.vstack([
        rng.standard_normal((n_side, D)).astype(np.float32) * 0.6,
        rng.standard_normal((n_side, D)).astype(np.float32) * 0.6 + np.eye(1, D, 0, dtype=np.float32)[0] * 3.0,
    ])
    n = 2 * n_side
    # Dense connected bipartite-plus-chain graph (> 140 nodes) so eigsh path runs
    rows, cols, vals = [], [], []
    for i in range(n - 1):
        rows.extend([i, i + 1])
        cols.extend([i + 1, i])
        vals.extend([1.0, 1.0])
    for i in range(n_side):
        j = n_side + ((i * 7) % n_side)
        rows.extend([i, j])
        cols.extend([j, i])
        vals.extend([0.2, 0.2])
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    w_axis = np.zeros(D, dtype=np.float64)
    w_axis[0] = 1.0
    return W, X1, n_side, X2, w_axis


def test_fiedler_shifted_operator_places_trivial_u1_at_minus_one(monkeypatch):
    """Deflated Fiedler LinearOperator must map trivial eigenvector u1 to -1.0 (never 0.0)."""
    W, X1, na1, X2, w_axis = _make_connected_pair(n_side=85, seed=1)
    deg = np.asarray(W.sum(axis=1)).ravel()
    u1 = np.sqrt(deg)
    u1 /= np.linalg.norm(u1)

    captured = {}
    orig_eigsh = fissure_stats.eigsh

    def spy_eigsh(op, *args, **kwargs):
        captured["op"] = op
        return orig_eigsh(op, *args, **kwargs)

    monkeypatch.setattr(fissure_stats, "eigsh", spy_eigsh)
    s1_a, s1_b, s2 = fiedler_central_tube_arclength(W, X1, na1, X2, w_axis)
    assert len(s1_a) > 0 and len(s1_b) > 0 and len(s2) > 0
    assert "op" in captured
    rayleigh_u1 = float(np.dot(u1, captured["op"].matvec(u1)))
    assert rayleigh_u1 == pytest.approx(-1.0, abs=1e-9)


def test_fiedler_arpack_no_convergence_falls_back_cleanly(monkeypatch):
    """ArpackNoConvergence during Lanczos Fiedler solve must recover or fall back to linear axis without raising."""
    W, X1, na1, X2, w_axis = _make_connected_pair(n_side=85, seed=2)

    # Case 1: No partial eigenvectors -> graceful fallback to w_axis projection
    def raise_empty(*args, **kwargs):
        raise ArpackNoConvergence("mock no-conv", np.empty(0), np.empty((W.shape[0], 0)))

    monkeypatch.setattr(fissure_stats, "eigsh", raise_empty)
    s1_a, s1_b, s2 = fiedler_central_tube_arclength(W, X1, na1, X2, w_axis)
    assert np.allclose(s1_a, X1[:na1].astype(np.float64) @ w_axis)
    assert np.allclose(s1_b, X1[na1:].astype(np.float64) @ w_axis)
    assert np.allclose(s2, X2.astype(np.float64) @ w_axis)

    # Case 2: Partial eigenvector returned on first ArpackNoConvergence -> uses it cleanly
    partial = np.linspace(-1.0, 1.0, W.shape[0], dtype=np.float64)[:, None]
    partial /= np.linalg.norm(partial)

    def raise_partial(*args, **kwargs):
        raise ArpackNoConvergence("mock partial", np.array([0.5]), partial)

    monkeypatch.setattr(fissure_stats, "eigsh", raise_partial)
    p1_a, p1_b, p2 = fiedler_central_tube_arclength(W, X1, na1, X2, w_axis)
    assert np.all(np.isfinite(p1_a)) and np.all(np.isfinite(p1_b)) and np.all(np.isfinite(p2))


def test_schaefer_strimmer_v_floor_ignores_tiny_noise_feature():
    """A single near-zero-variance rounding-noise feature must not collapse v_floor and hijack w*."""
    rng = np.random.default_rng(11)
    n_side = 60
    D = 10
    Xa = rng.standard_normal((n_side, D))
    Xb = rng.standard_normal((n_side, D))
    Xb[:, 0] += 6.0
    # Feature 8 has tiny rounding noise (var ~ 1e-16), collapsing min(pos_v)*1e-6 to ~1e-22 on main;
    # Feature 9 has zero within-class variance and a 1e-6 rounding-noise mean shift.
    Xa[:, 8] = rng.standard_normal(n_side) * 1e-8
    Xb[:, 8] = rng.standard_normal(n_side) * 1e-8
    Xa[:, 9] = 0.0
    Xb[:, 9] = 1e-6

    w = schaefer_strimmer_fisher_axis(Xa, Xb)
    assert w is not None
    assert abs(w[0]) > 0.8
    assert abs(w[9]) < 0.3


def test_readme_clarifies_v010_preprint_vs_v04x():
    """README must explicitly note that paper/FISSURE.pdf describes v0.1.0 while v0.4.x uses the unified solver."""
    readme = (Path(fissure.__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert "v0.1.0" in readme and "v0.4.x" in readme
    assert "\u2014" not in readme.splitlines()[6]
