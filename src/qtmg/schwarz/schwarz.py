# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Single-level overlapping Schwarz preconditioner with quadratic CAP."""

from collections.abc import Callable
from typing import Self

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray, sparse, xp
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

    """

    def __init__(
        self,
        overlapping: OverlappingPartition,
        solver_factory: Callable[[], WFSolver],
        cap_strength: float = 0.0,
        mode: str = "ras",
        dtype=xp.complex128,
    ) -> None:
        if not callable(solver_factory):
            raise TypeError(
                "solver_factory must be a callable returning a WFSolver instance."
            )
        if mode not in ("ras", "weighted"):
            raise ValueError("mode must be 'ras' or 'weighted'.")

        n_orbitals = int(overlapping.core.owner.size)
        super().__init__(dtype=xp.dtype(dtype), shape=(n_orbitals, n_orbitals))

        self.overlapping = overlapping
        self.cap_strength = float(cap_strength)
        self.mode = mode

        reach = max(
            (float(d.max()) for d in overlapping.distances if d.size),
            default=0.0,
        )
        self._cap_ramps = [
            (d / reach) ** 2 if reach > 0 else xp.zeros_like(d)
            for d in overlapping.distances
        ]

        self._solvers = [solver_factory() for _ in range(overlapping.n_domains)]
        self._submatrices: list | None = None

    @profiler.profile(label="SchwarzPreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix) -> None:
        """Extract domain submatrices, add CAP, and factorize locally.

        Parameters
        ----------
        a : sparse.spmatrix
            Global system matrix of shape ``(n_orbitals, n_orbitals)``.

        """
        if a.shape != self.shape:
            raise ValueError(f"Expected matrix of shape {self.shape}, got {a.shape}.")

        a_csr = a.tocsr()
        submatrices = []
        for k, idx in enumerate(self.overlapping.indices):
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
        y = xp.zeros(x_2d.shape, dtype=self.dtype)

        for k, idx in enumerate(self.overlapping.indices):
            if self._submatrices[k] is None:
                continue

            z_k = self._solvers[k].solve(x_2d[idx])
            if z_k.ndim == 1:
                z_k = z_k[:, None]

            if self.mode == "ras":
                n_core = self.overlapping.n_core(k)
                if n_core > 0:
                    y[idx[:n_core]] = z_k[:n_core]
            else:
                y[idx] += self.overlapping.weights[k][:, None] * z_k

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
