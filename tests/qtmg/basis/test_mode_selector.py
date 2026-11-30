# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for local spectrum mode selectors."""

import pytest

from qtmg.basis import (
    AllModesSelector,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    SmallestModesSelector,
    WindowSelector,
    assemble_basis,
    solve_local_eigenproblems,
)
from qtmg.basis.mode_selector import call_selector, filter_eigenpairs, validate_selector
from qttools import xp


def test_mode_selectors_direct():
    """Verify All, Smallest, Nearest, and Window selectors on synthetic arrays."""
    vals = xp.asarray([3.0, 0.5, 2.0, 1.0, 4.0], dtype=xp.float64)
    vecs = xp.eye(5, dtype=xp.float64)

    xp.testing.assert_array_equal(
        AllModesSelector().select(vals, vecs), xp.asarray([0, 1, 2, 3, 4])
    )
    xp.testing.assert_array_equal(
        SmallestModesSelector(2).select(vals, vecs), xp.asarray([1, 3])
    )
    xp.testing.assert_array_equal(
        SmallestModesSelector(0).select(vals, vecs), xp.empty(0, dtype=xp.int64)
    )
    xp.testing.assert_array_equal(
        NearestModesSelector(target_energy=2.1, n_modes=2).select(vals, vecs),
        xp.asarray([2, 0]),
    )
    xp.testing.assert_array_equal(
        NearestModesSelector(target_energy=2.1, n_modes=0).select(vals, vecs),
        xp.empty(0, dtype=xp.int64),
    )
    xp.testing.assert_array_equal(
        WindowSelector(1.0, 3.0).select(vals, vecs), xp.asarray([3, 2, 0])
    )
    xp.testing.assert_array_equal(
        WindowSelector(1.0, 3.2, max_modes=2).select(vals, vecs), xp.asarray([2, 0])
    )
    xp.testing.assert_array_equal(
        WindowSelector(1.0, 3.0, max_modes=0).select(vals, vecs),
        xp.empty(0, dtype=xp.int64),
    )

    # Empty input arrays.
    empty_vals = xp.empty(0, dtype=xp.float64)
    empty_vecs = xp.empty((5, 0), dtype=xp.float64)
    for selector in (
        AllModesSelector(),
        SmallestModesSelector(3),
        NearestModesSelector(1.0, 3),
        WindowSelector(0.0, 5.0),
    ):
        assert selector.select(empty_vals, empty_vecs).size == 0


def test_mode_selectors_complex_eigenvalues():
    """Selectors handle complex eigenvalues using real part or complex distance."""
    vals = xp.asarray([1.0 + 0.5j, 1.0 - 0.1j, 2.5 + 0.2j], dtype=xp.complex128)
    vecs = xp.eye(3, dtype=xp.complex128)

    nearest = NearestModesSelector(target_energy=1.0 + 0.0j, n_modes=1)
    xp.testing.assert_array_equal(nearest.select(vals, vecs), xp.asarray([1]))

    window = WindowSelector(0.5, 1.5)
    xp.testing.assert_array_equal(window.select(vals, vecs), xp.asarray([0, 1]))


def test_selector_helpers():
    """Verify validate_selector, call_selector, and filter_eigenpairs."""
    vals = xp.asarray([2.0, 0.5, 1.5], dtype=xp.float64)
    vecs = xp.eye(3, dtype=xp.float64)

    validate_selector(None)
    validate_selector(SmallestModesSelector(2))
    validate_selector(lambda v, u: [0])

    xp.testing.assert_array_equal(
        call_selector(None, vals, vecs), xp.asarray([0, 1, 2])
    )
    xp.testing.assert_array_equal(
        call_selector(lambda v, u: [2, 1], vals, vecs), xp.asarray([2, 1])
    )

    f_vals, f_vecs = filter_eigenpairs(vals, vecs, SmallestModesSelector(2))
    xp.testing.assert_allclose(f_vals, xp.asarray([0.5, 1.5]))
    assert f_vecs.shape == (3, 2)
    assert f_vecs.base is None

    empty_vals, empty_vecs = filter_eigenpairs(vals, vecs, WindowSelector(10.0, 20.0))
    assert empty_vals.shape == (0,)
    assert empty_vecs.shape == (3, 0)


def test_mode_selectors_with_basis_assembly(chain_hs):
    """Verify All, Smallest, Nearest, Window, and callable selectors in assemble_basis."""
    h, s, op = chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
    spectrum = solve_local_eigenproblems(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver()
    )

    # AllModesSelector keeps every local mode.
    b_all = assemble_basis(op, spectrum, AllModesSelector())
    expected_all = sum(int(idx.size) for idx in op.indices)
    assert b_all.n_coarse == expected_all

    # SmallestModesSelector keeps k smallest modes.
    b_small = assemble_basis(op, spectrum, SmallestModesSelector(2))
    assert b_small.n_coarse == 4
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            b_small.eigenvalues[k], xp.sort(spectrum.eigenvalues[k])[:2], atol=1e-12
        )

    # WindowSelector keeps modes inside [e_min, e_max], optionally capped by max_modes.
    b_win = assemble_basis(op, spectrum, WindowSelector(1.0, 3.0))
    for k in range(op.n_domains):
        vals = b_win.eigenvalues[k]
        if vals.size > 0:
            assert bool(xp.all((vals >= 1.0) & (vals <= 3.0)))

    b_win_cap = assemble_basis(op, spectrum, WindowSelector(0.0, 5.0, max_modes=2))
    assert all(int(sz) <= 2 for sz in b_win_cap.domain_sizes)

    # Empty window yields 0-column basis cleanly.
    b_empty = assemble_basis(op, spectrum, WindowSelector(100.0, 200.0))
    assert b_empty.n_coarse == 0
    assert b_empty.prolongation.shape == (12, 0)

    # Custom callable selector (pick the largest eigenvalue per domain).
    b_custom = assemble_basis(
        op, spectrum, lambda vals, vecs: xp.asarray([int(xp.argmax(vals))])
    )
    assert b_custom.n_coarse == op.n_domains
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            b_custom.eigenvalues[k], xp.asarray([xp.max(spectrum.eigenvalues[k])])
        )


def test_mode_selector_invalid_arguments():
    """Invalid selector arguments raise clear ValueError / TypeError."""
    with pytest.raises(ValueError, match="non-negative"):
        SmallestModesSelector(-1)
    with pytest.raises(ValueError, match="non-negative"):
        NearestModesSelector(1.0, -1)
    with pytest.raises(ValueError, match="e_min"):
        WindowSelector(3.0, 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        WindowSelector(1.0, 2.0, max_modes=-1)
    with pytest.raises(TypeError, match="selector"):
        validate_selector("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="selector"):
        call_selector("bad", xp.empty(0), xp.empty((0, 0)))  # type: ignore[arg-type]
