# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Single-level overlapping Schwarz preconditioner with quadratic CAP."""

from collections.abc import Callable
from typing import Self

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qtmg.redistribution.redistribution import DomainRedistributor, _to_local_csr
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import WFSolver

profiler = Profiler()


class SchwarzPreconditioner(sparse.linalg.LinearOperator):
    """Single-level overlapping Schwarz preconditioner.

    Applies local subdomain solves on an ``OverlappingPartition`` with an
    optional quadratic Complex Absorbing Potential (CAP) in the overlap
    region:

    .. math::

        V_{\\text{CAP}, k} = i \\, s \\,
        \\operatorname{diag}\\!\\left(\\left(\\frac{d_k}{\\text{reach}}\\right)^2\\right)

    where :math:`s` is ``cap_strength`` and :math:`\\text{reach}` is the
    maximum overlap distance across all domains.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partition.
    solver_factory : Callable[[], WFSolver]
        Callable (class or zero-argument factory) that creates an
        independent ``WFSolver`` instance for each domain.
    cap_strength : float, optional
        Strength :math:`s` of the quadratic CAP potential in the overlap
        region (0 in the core, :math:`i \\, s` at the outermost overlap).
    mode : str, optional
        How local corrections are combined: ``"ras"`` (Restricted
        Additive Schwarz, keeping only core rows) or ``"weighted"``
        (partition-of-unity weighted sum). Default is ``"ras"``.
    dtype : data-type, optional
        Matrix and operator data type. Default is ``xp.complex128``.
    comm : _SubCommunicator, optional
        Subcommunicator for distributed execution. When provided (with
        ``comm.size > 1``), an internal :class:`DomainRedistributor` is
        created with default balanced row and domain splits. Mutually
        exclusive with ``redistributor``.
    redistributor : DomainRedistributor, optional
        Pre-built redistributor defining the row-block split and domain
        ownership across ranks. Preferred when sharing a redistributor
        with other distributed components or using custom
        ``row_offsets`` / ``domain_owner``. Mutually exclusive with
        ``comm``.

    """

    def __init__(
        self,
        overlapping: OverlappingPartition,
        solver_factory: Callable[[], WFSolver],
        cap_strength: float = 0.0,
        mode: str = "ras",
        dtype=xp.complex128,
        comm: _SubCommunicator | None = None,
        redistributor: DomainRedistributor | None = None,
    ) -> None:
        if not callable(solver_factory):
            raise TypeError(
                "solver_factory must be a callable returning a WFSolver instance."
            )
        if mode not in ("ras", "weighted"):
            raise ValueError("mode must be 'ras' or 'weighted'.")
        if comm is not None and redistributor is not None:
            raise ValueError("Pass either 'comm' or 'redistributor', not both.")

        if redistributor is not None:
            if redistributor.overlapping is not overlapping:
                raise ValueError(
                    "redistributor.overlapping must match the provided overlapping "
                    "partition."
                )
            self.redistributor: DomainRedistributor | None = redistributor
            self.comm: _SubCommunicator | None = redistributor.comm
        elif comm is not None and comm.size > 1:
            self.redistributor = DomainRedistributor(overlapping, comm=comm)
            self.comm = comm
        else:
            self.redistributor = None
            self.comm = comm

        if self.redistributor is not None:
            n_local_rows = self.redistributor.n_local_rows
            self.local_overlapping = self.redistributor.local_overlapping
            reach = self.redistributor.global_reach
        else:
            n_local_rows = int(overlapping.core.owner.size)
            self.local_overlapping = overlapping
            reach = max(
                (float(d.max()) for d in overlapping.distances if d.size),
                default=0.0,
            )

        super().__init__(dtype=xp.dtype(dtype), shape=(n_local_rows, n_local_rows))

        self.overlapping = overlapping
        self.cap_strength = float(cap_strength)
        self.mode = mode

        self._cap_ramps = [
            (d / reach) ** 2 if reach > 0 else xp.zeros_like(d)
            for d in self.local_overlapping.distances
        ]

        self._solvers = [
            solver_factory() for _ in range(self.local_overlapping.n_domains)
        ]
        self._submatrices: list | None = None

    @profiler.profile(label="SchwarzPreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | DCSX) -> None:
        """Extract domain submatrices, add CAP, and factorize locally.

        Parameters
        ----------
        a : sparse.spmatrix or DCSX
            System matrix. In serial mode, the full matrix of shape
            ``(n_orbitals, n_orbitals)``. In distributed mode, the local
            row-block slice of shape ``(n_local_rows, n_orbitals)``. If
            ``DCSX``, it must be full (``symmetry=None``) and allocated.

        """
        if self.redistributor is not None:
            a_csr = self.redistributor.redistribute_matrix(
                a, filter_cols=True, dtype=self.dtype
            )
        else:
            a_csr = _to_local_csr(a, self.shape, dtype=self.dtype)

        submatrices = []
        for k, idx in enumerate(self.local_overlapping.indices):
            if idx.size == 0:
                submatrices.append(None)
                continue

            solver = self._solvers[k]
            fmt = solver.preferred_format
            a_rows = a_csr[idx, :]
            a_k = a_rows[:, idx].astype(self.dtype, copy=False).asformat(fmt)
            del a_rows
            if self.cap_strength != 0.0:
                cap = sparse.diags(
                    1j * self.cap_strength * self._cap_ramps[k],
                    format=fmt,
                    dtype=self.dtype,
                )
                a_k = (a_k + cap).asformat(fmt)
                del cap

            if fmt == "csr":
                a_k.indptr = a_k.indptr.astype(xp.int32, copy=False)
                a_k.indices = a_k.indices.astype(xp.int32, copy=False)

            solver.analyze(a_k)
            solver.factorize(a_k)
            submatrices.append(a_k)

        del a_csr
        self._submatrices = submatrices

    @profiler.profile(label="SchwarzPreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if self._submatrices is None:
            raise RuntimeError(
                "SchwarzPreconditioner must be preprocessed before applying."
            )

        x = xp.asarray(x, dtype=self.dtype)
        is_1d = x.ndim == 1
        x_2d = x[:, None] if is_1d else x
        if x_2d.shape[1] == 0:
            return xp.empty((self.shape[0], 0), dtype=self.dtype)

        if self.redistributor is not None:
            x_work = self.redistributor.gather_to_local(x_2d)
        else:
            x_work = x_2d

        y_work = xp.zeros(x_work.shape, dtype=self.dtype)

        for k, idx in enumerate(self.local_overlapping.indices):
            if self._submatrices[k] is None:
                continue

            z_k = self._solvers[k].solve(x_work[idx])
            if z_k.ndim == 1:
                z_k = z_k[:, None]

            if self.mode == "ras":
                n_core = self.local_overlapping.n_core(k)
                if n_core > 0:
                    y_work[idx[:n_core]] = z_k[:n_core]
            else:
                y_work[idx] += self.local_overlapping.weights[k][:, None] * z_k

        if self.redistributor is not None:
            scatter_mode = "core" if self.mode == "ras" else "sum"
            y = self.redistributor.scatter_from_local(y_work, mode=scatter_mode)
        else:
            y = y_work

        return y[:, 0] if is_1d else y

    def close(self) -> None:
        """Releases all subdomain solver resources and cached submatrices."""
        for solver in self._solvers:
            solver.close()
        self._submatrices = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)
