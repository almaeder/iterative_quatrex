# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Local subdomain eigenvalue problem builders."""

from abc import ABC, abstractmethod

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qtmg.redistribution.redistribution import DomainRedistributor, _to_local_csr
from qttools import sparse, xp
from qttools.datastructures.dcsx import DCSX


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
    h : sparse.spmatrix or DCSX
        Global Hamiltonian (or effective operator) matrix of shape
        ``(n_orbitals, n_orbitals)`` in serial mode, or local row-block
        slice of shape ``(n_local_rows, n_orbitals)`` when
        ``redistributor`` is provided.
    s : sparse.spmatrix or DCSX, optional
        Global (or local row-block) overlap matrix matching ``h``. If
        ``None``, a standard eigenvalue problem ``H_k v = lam v`` is
        formed.
    cap_strength : float, optional
        Strength :math:`s` of an optional quadratic CAP potential
        :math:`i s (d_k / \\text{reach})^2` added to the diagonal of
        ``H_k``. Default is ``0.0`` (no CAP).
    dtype : xp.dtype, optional
        Optional target dtype for the extracted submatrices. If
        ``None``, preserves the input matrix dtype (promoting to
        complex if ``cap_strength != 0``).
    redistributor : DomainRedistributor, optional
        Pre-built redistributor for distributed row-block inputs. When
        provided, ``h`` and ``s`` are redistributed once onto the
        rank-local orbital union ``(|U_r|, |U_r|)`` and CAP scaling uses
        ``redistributor.global_reach``.

    """

    def __init__(
        self,
        h: sparse.spmatrix | DCSX,
        s: sparse.spmatrix | DCSX | None = None,
        *,
        cap_strength: float = 0.0,
        dtype: xp.dtype | None = None,
        redistributor: DomainRedistributor | None = None,
    ) -> None:
        self.redistributor = redistributor
        if redistributor is not None:
            self._h = redistributor.redistribute_matrix(h, filter_cols=True)
            self._s = (
                redistributor.redistribute_matrix(s, filter_cols=True)
                if s is not None
                else None
            )
            self._reach: float | None = redistributor.global_reach
        else:
            if len(h.shape) != 2 or h.shape[0] != h.shape[1]:
                raise ValueError(f"h must be a square 2D matrix, got shape {h.shape}.")
            if s is not None and s.shape != h.shape:
                raise ValueError(f"s shape {s.shape} does not match h shape {h.shape}.")
            self._h = _to_local_csr(h, h.shape)
            self._s = _to_local_csr(s, s.shape) if s is not None else None
            self._reach = None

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
            reach = (
                self._reach
                if self._reach is not None
                else max(
                    (float(d.max()) for d in overlapping.distances if d.size),
                    default=0.0,
                )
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
