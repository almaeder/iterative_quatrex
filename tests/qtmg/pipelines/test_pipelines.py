# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for composable preconditioner pipelines."""

import numpy as np
import pytest

from qtmg.basis import (
    CoarsePreconditioner,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    build_basis,
)
from qtmg.gmres.gmres import BlockGMRES
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.pipelines import (
    AdditivePreconditioner,
    MultiplicativePreconditioner,
    two_level_preconditioner,
)
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator


class _CountingOp(LinearOperator):
    """LinearOperator wrapping a dense matrix that counts preprocess() calls."""

    def __init__(self, mat):
        self._mat = xp.asarray(mat)
        super().__init__(dtype=self._mat.dtype, shape=self._mat.shape)
        self.preprocess_calls = 0

    def preprocess(self, a):
        del a
        self.preprocess_calls += 1

    def _matvec(self, x):
        return self._mat @ x

    def _matmat(self, x):
        return self._mat @ x


def test_additive_preconditioner_1d_and_2d():
    """AdditivePreconditioner computes weighted sum for 1D and 2D RHS."""
    rng = np.random.default_rng(0)
    m1 = xp.asarray(rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5)))
    m2 = xp.asarray(rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5)))
    op1, op2 = _CountingOp(m1), _CountingOp(m2)

    add = AdditivePreconditioner([op1, op2], weights=[0.5, 2.0])
    a = sparse.eye(5, format="csr", dtype=xp.complex128)
    add.preprocess(a)
    assert op1.preprocess_calls == 1
    assert op2.preprocess_calls == 1

    x1 = xp.asarray(rng.standard_normal(5) + 1j * rng.standard_normal(5))
    xp.testing.assert_allclose(add @ x1, 0.5 * (m1 @ x1) + 2.0 * (m2 @ x1), atol=1e-12)

    x2 = xp.asarray(rng.standard_normal((5, 3)) + 1j * rng.standard_normal((5, 3)))
    xp.testing.assert_allclose(add @ x2, 0.5 * (m1 @ x2) + 2.0 * (m2 @ x2), atol=1e-12)


def test_multiplicative_preconditioner_and_deduplicated_preprocess():
    """MultiplicativePreconditioner applies residual correction and preprocesses unique ops once."""
    rng = np.random.default_rng(1)
    n = 6
    a_dense = xp.asarray(
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ) + 4.0 * xp.eye(n, dtype=xp.complex128)
    a = sparse.csr_matrix(a_dense)

    m_s = (
        xp.asarray(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.1
    )
    m_c = (
        xp.asarray(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.1
    )
    op_s, op_c = _CountingOp(m_s), _CountingOp(m_c)

    vcycle = MultiplicativePreconditioner([op_s, op_c, op_s])
    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = vcycle @ xp.ones(n, dtype=xp.complex128)

    vcycle.preprocess(a)
    # op_s appears twice in [op_s, op_c, op_s] but must only be preprocessed once.
    assert op_s.preprocess_calls == 1
    assert op_c.preprocess_calls == 1

    r = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    z1 = m_s @ r
    z2 = z1 + m_c @ (r - a_dense @ z1)
    z3 = z2 + m_s @ (r - a_dense @ z2)

    xp.testing.assert_allclose(vcycle @ r, z3, atol=1e-12)
    xp.testing.assert_allclose(vcycle @ r[:, 0], z3[:, 0], atol=1e-12)


def test_nested_pipeline_composition():
    """AdditivePreconditioner can be nested inside MultiplicativePreconditioner."""
    rng = np.random.default_rng(2)
    n = 4
    a = sparse.eye(n, format="csr", dtype=xp.complex128) * 2.0
    m1 = xp.eye(n, dtype=xp.complex128) * 0.2
    m2 = xp.eye(n, dtype=xp.complex128) * 0.3
    m3 = xp.eye(n, dtype=xp.complex128) * 0.5
    op1, op2, op3 = _CountingOp(m1), _CountingOp(m2), _CountingOp(m3)

    inner = AdditivePreconditioner([op1, op2])
    outer = MultiplicativePreconditioner([inner, op3])
    outer.preprocess(a)

    assert op1.preprocess_calls == 1
    assert op2.preprocess_calls == 1
    assert op3.preprocess_calls == 1

    # Inner applies 0.5 * I -> A z1 = 1.0 * r -> residual is 0 -> z2 = 0.5 * r.
    r = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    xp.testing.assert_allclose(outer @ r, 0.5 * r, atol=1e-12)


@pytest.mark.parametrize(
    "mode", ["vcycle", "multiplicative", "coarse_first", "additive"]
)
def test_two_level_factory_modes_and_gmres(mode: str):
    """All two_level_preconditioner modes work end-to-end with Schwarz + Coarse + BlockGMRES."""
    n = 48
    energy = 0.5
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (6, 1, 1))

    h_diag = xp.full(n, 2.0, dtype=xp.float64)
    h_off = xp.full(n - 1, -1.0, dtype=xp.float64)
    h = sparse.diags([h_off, h_diag, h_off], offsets=[-1, 0, 1], format="csr")
    s = sparse.eye(n, format="csr", dtype=xp.float64)

    sig_diag = xp.zeros(n, dtype=xp.complex128)
    sig_diag[0] = -0.5j
    sig_diag[-1] = -0.5j
    a = (energy * s - h - sparse.diags([sig_diag], offsets=[0], format="csr")).tocsr()

    op = add_overlap(partition, coords, lattice, overlap_hops=3, graph=h)
    schwarz = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=energy, n_modes=4),
    )
    coarse = CoarsePreconditioner(basis, SuperLU, restriction="galerkin")

    precond = two_level_preconditioner(schwarz, coarse, mode=mode)
    precond.preprocess(a)

    b = xp.zeros((n, 2), dtype=xp.complex128)
    b[0, 0] = 1.0
    b[-1, 1] = 1.0
    x, info = BlockGMRES(rtol=1e-8, restart=10, maxiter=30).solve(a, b, M=precond)
    assert info == 0
    xp.testing.assert_allclose(a @ x, b, atol=1e-7)


def test_invalid_pipeline_arguments():
    """Invalid operator lists, shapes, weights, or modes raise ValueError."""
    op4 = _CountingOp(xp.eye(4, dtype=xp.complex128))
    op5 = _CountingOp(xp.eye(5, dtype=xp.complex128))

    with pytest.raises(ValueError, match="non-empty"):
        AdditivePreconditioner([])
    with pytest.raises(ValueError, match="shape"):
        AdditivePreconditioner([op4, op5])
    with pytest.raises(ValueError, match="weights"):
        AdditivePreconditioner([op4, op4], weights=[1.0])
    with pytest.raises(ValueError, match="mode"):
        two_level_preconditioner(op4, op4, mode="invalid")
    with pytest.raises(ValueError, match="weights"):
        two_level_preconditioner(op4, op4, mode="vcycle", weights=(1.0, 1.0))

    precond = MultiplicativePreconditioner([op4])
    with pytest.raises(ValueError, match="shape"):
        precond.preprocess(sparse.eye(5, format="csr"))
