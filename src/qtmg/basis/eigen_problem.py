# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Local subdomain eigenvalue problem builders."""

from abc import ABC, abstractmethod

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import sparse, xp


class LocalEigenproblem(ABC):
    """Abstract builder for local subdomain (generalized) eigenproblems.

    Subclasses define how the local matrix pair ``(lhs_k, rhs_k)`` is
    assembled for domain ``k`` of an :class:`OverlappingPartition`,
    representing :math:`\\text{lhs}_k v = \\lambda \\,\\text{rhs}_k v`
    (or :math:`\\text{lhs}_k v = \\lambda v` when ``rhs_k is None``).

    """

    @abstractmethod
    def build(
        self,
        domain_id: int,
        overlapping: OverlappingPartition,
    ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
        """Builds the local eigenproblem matrices for ``domain_id``.

        Parameters
        ----------
        domain_id : int
            Index of the domain in ``overlapping``.
        overlapping : OverlappingPartition
            The overlapping orbital partitioning.

        Returns
        -------
        lhs : sparse.spmatrix
            Local left-hand-side sparse matrix of shape ``(n_k, n_k)``.
        rhs : sparse.spmatrix or None
            Local right-hand-side sparse matrix of shape ``(n_k, n_k)``,
            or ``None`` for a standard eigenvalue problem.

        """
        ...


class HamiltonianOverlapProblem(LocalEigenproblem):
    """Standing-wave local GEP :math:`H_k v = \\lambda S_k v`.

    Extracts the principal submatrices :math:`H_k = H[I_k, I_k]` and
    :math:`S_k = S[I_k, I_k]` (optional) on each overlapping domain
    :math:`\\Omega_k`. Optionally adds a quadratic Complex Absorbing
    Potential (CAP) to :math:`H_k` in the overlap region (disabled by
    default).

    Parameters
    ----------
    h : sparse.spmatrix
        Global Hamiltonian (or effective operator) matrix of shape
        ``(n_orbitals, n_orbitals)``.
    s : sparse.spmatrix, optional
        Global overlap matrix of shape ``(n_orbitals, n_orbitals)``.
        If ``None``, a standard eigenvalue problem ``H_k v = lam v`` is
        formed.
    cap_strength : float, optional
        Strength :math:`s` of an optional quadratic CAP potential
        :math:`i s (d_k / \\text{reach})^2` added to the diagonal of
        ``H_k``. Default is ``0.0`` (no CAP).
    dtype : xp.dtype, optional
        Optional target dtype for the extracted submatrices. If
        ``None``, preserves the input matrix dtype (promoting to
        complex if ``cap_strength != 0``).

    """

    def __init__(
        self,
        h: sparse.spmatrix,
        s: sparse.spmatrix | None = None,
        *,
        cap_strength: float = 0.0,
        dtype: xp.dtype | None = None,
    ) -> None:
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f"h must be a square 2D matrix, got shape {h.shape}.")
        if s is not None and s.shape != h.shape:
            raise ValueError(f"s shape {s.shape} does not match h shape {h.shape}.")

        self._h = h.tocsr()
        self._s = s.tocsr() if s is not None else None
        self.cap_strength = float(cap_strength)
        if dtype is None:
            base_dtype = (
                xp.result_type(self._h.dtype, self._s.dtype)
                if self._s is not None
                else self._h.dtype
            )
            if self.cap_strength != 0.0:
                base_dtype = xp.result_type(base_dtype, xp.complex128)
            self.dtype = xp.dtype(base_dtype)
        else:
            self.dtype = xp.dtype(dtype)

    def build(
        self,
        domain_id: int,
        overlapping: OverlappingPartition,
    ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
        """Extracts ``(H_k, S_k)`` for domain ``domain_id``.

        Parameters
        ----------
        domain_id : int
            Index of the domain in ``overlapping``.
        overlapping : OverlappingPartition
            The overlapping orbital partitioning.

        Returns
        -------
        h_k : sparse.spmatrix
            Local Hamiltonian CSC submatrix of shape ``(n_k, n_k)``.
        s_k : sparse.spmatrix or None
            Local overlap CSC submatrix of shape ``(n_k, n_k)``, or
            ``None`` if no global overlap matrix was provided.

        """
        n_orbitals = int(overlapping.core.owner.size)
        if self._h.shape != (n_orbitals, n_orbitals):
            raise ValueError(
                f"Matrix shape {self._h.shape} does not match partition size "
                f"{(n_orbitals, n_orbitals)}."
            )

        idx = overlapping.indices[domain_id]
        h_k = self._h[idx, :][:, idx].astype(self.dtype).tocsc()

        if self.cap_strength != 0.0:
            reach = max(
                (float(d.max()) for d in overlapping.distances if d.size),
                default=0.0,
            )
            if reach > 0.0:
                ramp = (overlapping.distances[domain_id] / reach) ** 2
                cap = sparse.diags(
                    1j * self.cap_strength * ramp,
                    format="csc",
                    dtype=self.dtype,
                )
                h_k = h_k + cap

        s_k = (
            self._s[idx, :][:, idx].astype(self.dtype).tocsc()
            if self._s is not None
            else None
        )
        return h_k, s_k
