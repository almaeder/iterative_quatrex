# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for local subdomain eigenproblem builders."""

import pytest

from qtmg.basis import (
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    LocalEigenproblem,
    NearestModesSelector,
    build_basis,
)
from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import sparse, xp


@pytest.mark.parametrize("complex_hopping", [False, True])
@pytest.mark.parametrize("non_orthogonal", [False, True])
def test_hamiltonian_overlap_problem_submatrices(
    chain_hs, complex_hopping: bool, non_orthogonal: bool
):
    """HamiltonianOverlapProblem extracts CSC principal submatrices matching H and S."""
    h, s, op = chain_hs(
        n=12,
        partitions=(3, 1, 1),
        overlap_hops=1,
        complex_hopping=complex_hopping,
        non_orthogonal=non_orthogonal,
    )
    problem = HamiltonianOverlapProblem(h, s)
    expected_dtype = xp.complex128 if complex_hopping else xp.float64
    assert problem.dtype == expected_dtype

    h_dense = h.toarray()
    s_dense = s.toarray() if s is not None else None

    for k in range(op.n_domains):
        idx = op.indices[k]
        h_k, s_k = problem.build(k, op)
        assert sparse.isspmatrix_csc(h_k)
        assert h_k.shape == (idx.size, idx.size)
        assert h_k.dtype == expected_dtype
        xp.testing.assert_allclose(h_k.toarray(), h_dense[xp.ix_(idx, idx)])

        if non_orthogonal:
            assert s_k is not None
            assert sparse.isspmatrix_csc(s_k)
            assert s_k.shape == (idx.size, idx.size)
            assert s_k.dtype == expected_dtype
            assert s_dense is not None
            xp.testing.assert_allclose(s_k.toarray(), s_dense[xp.ix_(idx, idx)])
        else:
            assert s_k is None


def test_hamiltonian_overlap_problem_cap_and_dtype(chain_hs):
    """CAP promotes dtype to complex and adds an imaginary ramp only in the overlap."""
    h, s, op = chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=2)
    cap_strength = 0.75
    problem = HamiltonianOverlapProblem(h, s, cap_strength=cap_strength)
    assert problem.dtype == xp.complex128

    reach = max(float(d.max()) for d in op.distances if d.size)
    for k in range(op.n_domains):
        h_k, s_k = problem.build(k, op)
        assert h_k.dtype == xp.complex128
        assert s_k is not None and s_k.dtype == xp.complex128
        expected_imag = cap_strength * (op.distances[k] / reach) ** 2
        xp.testing.assert_allclose(xp.imag(h_k.diagonal()), expected_imag, atol=1e-12)

    # Explicit dtype override is respected.
    problem_c64 = HamiltonianOverlapProblem(h, s, dtype=xp.complex64)
    h_0, s_0 = problem_c64.build(0, op)
    assert h_0.dtype == xp.complex64
    assert s_0 is not None and s_0.dtype == xp.complex64


def test_custom_local_eigenproblem_composition(chain_hs):
    """A custom LocalEigenproblem subclass (e.g., adding Re(Sigma)) composes seamlessly."""
    h, s, op = chain_hs(n=8, partitions=(2, 1, 1), overlap_hops=1)
    sigma_diag = xp.zeros(8, dtype=xp.complex128)
    sigma_diag[0] = -0.3 - 0.5j
    sigma_diag[-1] = -0.3 - 0.5j
    sigma = sparse.diags([sigma_diag], offsets=[0], format="csr")

    class ShiftedRealSigmaProblem(LocalEigenproblem):
        def __init__(self, h_mat, s_mat, sig_mat):
            self._h_eff = (h_mat + 0.5 * (sig_mat + sig_mat.conj().T)).real.tocsr()
            self._s = s_mat.tocsr()

        def build(
            self, domain_id: int, overlapping: OverlappingPartition
        ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
            idx = overlapping.indices[domain_id]
            return self._h_eff[idx, :][:, idx].tocsc(), self._s[idx, :][:, idx].tocsc()

    basis = build_basis(
        op,
        ShiftedRealSigmaProblem(h, s, sigma),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )
    assert basis.n_coarse == 4
    assert basis.prolongation.shape == (8, 4)


def test_eigenproblem_invalid_arguments(chain_hs):
    """Invalid matrix shapes raise clear ValueError."""
    h, s, _ = chain_hs(n=6, partitions=(2, 1, 1), overlap_hops=1)
    _, _, op_big = chain_hs(n=8, partitions=(2, 1, 1), overlap_hops=1)

    with pytest.raises(ValueError, match="square"):
        HamiltonianOverlapProblem(h[:4, :])
    with pytest.raises(ValueError, match="match"):
        HamiltonianOverlapProblem(h, s[:4, :4])

    problem = HamiltonianOverlapProblem(h, s)
    with pytest.raises(ValueError, match="partition size"):
        problem.build(0, op_big)
