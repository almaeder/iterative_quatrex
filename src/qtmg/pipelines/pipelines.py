# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Composable preconditioner pipelines (additive, multiplicative, V-cycle)."""

from collections.abc import Sequence
from typing import Self

from qtmg.redistribution.redistribution import _all_gather_rows, _build_row_gather_info
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator

_TWO_LEVEL_MODES = ("vcycle", "multiplicative", "coarse_first", "additive")

profiler = Profiler()


def _validate_operators(
    operators: Sequence[LinearOperator],
    dtype,
) -> tuple[tuple[LinearOperator, ...], tuple[int, int], xp.dtype]:
    """Validates a non-empty sequence of compatible square LinearOperators."""
    ops = tuple(operators)
    if not ops:
        raise ValueError("operators must be a non-empty sequence.")

    shape = ops[0].shape
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"Operators must be square, got shape {shape}.")

    for i, op in enumerate(ops[1:], start=1):
        if op.shape != shape:
            raise ValueError(f"Operator {i} has shape {op.shape}, expected {shape}.")

    if dtype is None:
        resolved_dtype = xp.result_type(*(op.dtype for op in ops))
    else:
        resolved_dtype = xp.dtype(dtype)

    return ops, shape, resolved_dtype


def _resolve_comm(
    operators: Sequence[LinearOperator],
    comm: _SubCommunicator | None,
) -> _SubCommunicator | None:
    """Resolves the active communicator from ``comm`` and component operators."""
    op_comms: list[_SubCommunicator] = []
    for op in operators:
        op_comm = getattr(op, "comm", None)
        if op_comm is not None and op_comm.size > 1:
            op_comms.append(op_comm)

    if comm is not None:
        if comm.size > 1:
            for op_comm in op_comms:
                if op_comm is not comm:
                    raise ValueError(
                        "Component operator communicator does not match provided 'comm'."
                    )
        elif op_comms:
            raise ValueError(
                "Component operators use a distributed communicator, but a "
                "single-rank 'comm' was provided."
            )
        return comm

    if not op_comms:
        return None

    inferred = op_comms[0]
    for op_comm in op_comms[1:]:
        if op_comm is not inferred:
            raise ValueError(
                "Component operators use conflicting distributed communicators."
            )
    return inferred


def _validate_matrix(
    a: sparse.spmatrix | LinearOperator | DCSX,
    n_local_rows: int,
    n_global: int,
    is_distributed: bool,
) -> None:
    """Validates system matrix symmetry and shape for serial or distributed mode."""
    if isinstance(a, DCSX) and a.symmetry is not None:
        raise ValueError(
            "Only full (non-symmetric) DCSX matrices are supported "
            f"(got symmetry={a.symmetry!r})."
        )
    expected_shape = (
        (n_local_rows, n_global) if is_distributed else (n_local_rows, n_local_rows)
    )
    if a.shape != expected_shape:
        raise ValueError(f"Expected matrix of shape {expected_shape}, got {a.shape}.")


def _unique_operators(
    operators: Sequence[LinearOperator],
) -> tuple[LinearOperator, ...]:
    """Returns unique operator instances preserving first-seen order."""
    seen: set[int] = set()
    unique: list[LinearOperator] = []
    for op in operators:
        op_id = id(op)
        if op_id not in seen:
            seen.add(op_id)
            unique.append(op)
    return tuple(unique)


def _components_flag(
    operators: Sequence[LinearOperator],
    attr_name: str,
) -> bool | None:
    """Checks a boolean lifecycle property across stateful component operators."""
    values = [
        bool(getattr(op, attr_name))
        for op in _unique_operators(operators)
        if hasattr(op, attr_name)
    ]
    if not values:
        return None
    return all(values)


def _call_unique(
    operators: Sequence[LinearOperator],
    method_name: str,
    *args,
) -> None:
    """Calls ``method_name(*args)`` once per unique operator instance that supports it."""
    for op in _unique_operators(operators):
        fn = getattr(op, method_name, None)
        if callable(fn):
            fn(*args)


def _call_factorize(
    operators: Sequence[LinearOperator],
    a: sparse.spmatrix | LinearOperator | DCSX,
) -> None:
    """Factorizes each unique operator, falling back to preprocess for legacy ops."""
    for op in _unique_operators(operators):
        factorize_fn = getattr(op, "factorize", None)
        if callable(factorize_fn):
            factorize_fn(a)
        elif not callable(getattr(op, "analyze", None)):
            preprocess_fn = getattr(op, "preprocess", None)
            if callable(preprocess_fn):
                preprocess_fn(a)


def _call_preprocess(
    operators: Sequence[LinearOperator],
    a: sparse.spmatrix | LinearOperator | DCSX,
) -> None:
    """Preprocesses each unique operator (or runs analyze + factorize if split-only)."""
    for op in _unique_operators(operators):
        preprocess_fn = getattr(op, "preprocess", None)
        if callable(preprocess_fn):
            preprocess_fn(a)
        else:
            analyze_fn = getattr(op, "analyze", None)
            if callable(analyze_fn):
                analyze_fn(a)
            factorize_fn = getattr(op, "factorize", None)
            if callable(factorize_fn):
                factorize_fn(a)


class AdditivePreconditioner(LinearOperator):
    """Additive combination of preconditioner operators.

    Applies :math:`M^{-1} r = \\sum_i w_i M_i^{-1} r` to 1D vectors or
    2D block right-hand sides.

    Parameters
    ----------
    operators : Sequence[LinearOperator]
        Non-empty sequence of square preconditioner operators with the
        same shape.
    weights : Sequence[float], optional
        Optional scalar weights :math:`w_i` for each operator. Defaults
        to ``1.0`` for every operator.
    dtype : data-type, optional
        Operator data type. If ``None``, inferred by promoting the
        dtypes of ``operators``.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed execution. If ``None``,
        inferred from component operators when any expose a distributed
        ``.comm`` attribute.

    """

    def __init__(
        self,
        operators: Sequence[LinearOperator],
        weights: Sequence[float] | None = None,
        *,
        dtype=None,
        comm: _SubCommunicator | None = None,
    ) -> None:
        ops, shape, resolved_dtype = _validate_operators(operators, dtype)
        if weights is None:
            resolved_weights = tuple(1.0 for _ in ops)
        else:
            resolved_weights = tuple(float(w) for w in weights)
            if len(resolved_weights) != len(ops):
                raise ValueError(
                    f"Expected {len(ops)} weights, got {len(resolved_weights)}."
                )

        super().__init__(dtype=resolved_dtype, shape=shape)
        self.operators = ops
        self.weights = resolved_weights
        self.comm: _SubCommunicator | None = _resolve_comm(ops, comm)
        self._is_distributed = self.comm is not None and self.comm.size > 1
        if self._is_distributed:
            assert self.comm is not None
            _, self._n_global, _, _ = _build_row_gather_info(shape[0], self.comm)
        else:
            self._n_global = int(shape[0])
        self._is_analyzed: bool = False
        self._is_factorized: bool = False

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed for all components."""
        comp = _components_flag(self.operators, "is_analyzed")
        if comp is not None:
            return comp
        return self._is_analyzed

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed for all components."""
        comp = _components_flag(self.operators, "is_factorized")
        if comp is not None:
            return self._is_factorized and comp
        return self._is_factorized

    @profiler.profile(label="AdditivePreconditioner: analyze", level="default")
    def analyze(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Analyzes every unique component operator that defines ``analyze``."""
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        _call_unique(self.operators, "analyze", a)
        self._is_analyzed = True
        self._is_factorized = False

    @profiler.profile(label="AdditivePreconditioner: factorize", level="default")
    def factorize(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Factorizes every unique component operator after :meth:`analyze`."""
        if not self.is_analyzed:
            raise RuntimeError(
                "AdditivePreconditioner must be analyzed before factorizing. "
                "Call analyze(a) first."
            )
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        _call_factorize(self.operators, a)
        self._is_analyzed = True
        self._is_factorized = True

    @profiler.profile(label="AdditivePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Preprocesses every unique component operator that defines ``preprocess``."""
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        _call_preprocess(self.operators, a)
        self._is_analyzed = True
        self._is_factorized = True

    @profiler.profile(label="AdditivePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if not self.is_factorized:
            raise RuntimeError(
                "AdditivePreconditioner must be factorized (or preprocessed) "
                "before applying."
            )
        x = xp.asarray(x, dtype=self.dtype)
        y = xp.zeros(x.shape, dtype=self.dtype)
        for weight, op in zip(self.weights, self.operators):
            if weight == 0.0:
                continue
            y += weight * (op @ x)
        return y

    def reset(self) -> None:
        """Resets symbolic analysis and factorization state on unique components."""
        self._is_analyzed = False
        self._is_factorized = False
        _call_unique(self.operators, "reset")

    def close(self) -> None:
        """Closes every unique component operator that defines ``close``."""
        self._is_analyzed = False
        self._is_factorized = False
        _call_unique(self.operators, "close")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)


class MultiplicativePreconditioner(LinearOperator):
    """Multiplicative residual-correction preconditioner pipeline.

    Applies a sequence of preconditioner stages :math:`(M_0^{-1}, \\dots, M_{m-1}^{-1})`
    via sequential residual correction:

    .. math::

        z_0 = 0, \\qquad z_{i+1} = z_i + M_i^{-1} (r - A z_i)

    Common domain-decomposition cycles are expressed directly as stage
    sequences:

    - Pre-smoothed multiplicative two-level: ``[smoother, coarse]``
    - Symmetric V-cycle: ``[smoother, coarse, smoother]``
    - Coarse-first / deflated-style: ``[coarse, smoother]``
    - Multi-level V-cycle: ``[s_0, ..., coarse_K, ..., s_0]``

    When the same operator instance appears multiple times (e.g.,
    ``smoother`` as both pre- and post-smoother), :meth:`preprocess`
    calls its ``preprocess(a)`` only once.

    Parameters
    ----------
    operators : Sequence[LinearOperator]
        Ordered sequence of square preconditioner operators with the
        same shape.
    dtype : data-type, optional
        Operator data type. If ``None``, inferred by promoting the
        dtypes of ``operators``.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed execution. If ``None``,
        inferred from component operators when any expose a distributed
        ``.comm`` attribute.

    """

    def __init__(
        self,
        operators: Sequence[LinearOperator],
        *,
        dtype=None,
        comm: _SubCommunicator | None = None,
    ) -> None:
        ops, shape, resolved_dtype = _validate_operators(operators, dtype)
        super().__init__(dtype=resolved_dtype, shape=shape)
        self.operators = ops
        self.comm: _SubCommunicator | None = _resolve_comm(ops, comm)
        self._is_distributed = self.comm is not None and self.comm.size > 1
        if self._is_distributed:
            assert self.comm is not None
            (
                self._row_counts,
                self._n_global,
                self._uniform_rows,
                self._gather_mask,
            ) = _build_row_gather_info(shape[0], self.comm)
        else:
            self._row_counts = None
            self._n_global = int(shape[0])
            self._uniform_rows = True
            self._gather_mask = None
        self._a: sparse.spmatrix | LinearOperator | DCSX | None = None
        self._is_analyzed: bool = False
        self._is_factorized: bool = False

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed for all stages."""
        comp = _components_flag(self.operators, "is_analyzed")
        if comp is not None:
            return comp
        return self._is_analyzed

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed for all stages."""
        comp = _components_flag(self.operators, "is_factorized")
        if comp is not None:
            return self._is_factorized and comp
        return self._is_factorized

    @profiler.profile(label="MultiplicativePreconditioner: analyze", level="default")
    def analyze(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Analyzes every unique stage operator that supports ``analyze``."""
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        _call_unique(self.operators, "analyze", a)
        self._a = None
        self._is_analyzed = True
        self._is_factorized = False

    @profiler.profile(label="MultiplicativePreconditioner: factorize", level="default")
    def factorize(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Stores ``a`` and factorizes every unique stage operator after :meth:`analyze`."""
        if not self.is_analyzed:
            raise RuntimeError(
                "MultiplicativePreconditioner must be analyzed before factorizing. "
                "Call analyze(a) first."
            )
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        self._a = a
        _call_factorize(self.operators, a)
        self._is_analyzed = True
        self._is_factorized = True

    @profiler.profile(label="MultiplicativePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | LinearOperator | DCSX) -> None:
        """Stores the system matrix ``a`` and preprocesses unique stage operators."""
        _validate_matrix(a, self.shape[0], self._n_global, self._is_distributed)
        self._a = a
        _call_preprocess(self.operators, a)
        self._is_analyzed = True
        self._is_factorized = True

    def _apply_a(self, z: NDArray) -> NDArray:
        assert self._a is not None
        if self._is_distributed and not (
            isinstance(self._a, DCSX)
            or bool(getattr(self._a, "is_distributed_input", False))
        ):
            assert self.comm is not None
            z_global = _all_gather_rows(
                z, self.comm, self._uniform_rows, self._gather_mask
            )
            return self._a @ z_global
        return self._a @ z

    @profiler.profile(label="MultiplicativePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if not self.is_factorized or self._a is None:
            raise RuntimeError(
                "MultiplicativePreconditioner must be factorized (or preprocessed) "
                "before applying."
            )

        r = xp.asarray(x, dtype=self.dtype)
        z = self.operators[0] @ r
        for op in self.operators[1:]:
            z = z + op @ (r - self._apply_a(z))
        return z

    def reset(self) -> None:
        """Clears cached matrix and resets symbolic analysis and factorization state."""
        self._a = None
        self._is_analyzed = False
        self._is_factorized = False
        _call_unique(self.operators, "reset")

    def close(self) -> None:
        """Clears cached matrix and closes unique stage operators."""
        self._a = None
        self._is_analyzed = False
        self._is_factorized = False
        _call_unique(self.operators, "close")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)


def two_level_preconditioner(
    smoother: LinearOperator,
    coarse: LinearOperator,
    *,
    mode: str = "vcycle",
    weights: tuple[float, float] | None = None,
    dtype=None,
    comm: _SubCommunicator | None = None,
) -> AdditivePreconditioner | MultiplicativePreconditioner:
    """Builds a standard two-level preconditioner from a smoother and coarse solver.

    Parameters
    ----------
    smoother : LinearOperator
        Fine-level smoother (e.g.,
        :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner`).
    coarse : LinearOperator
        Coarse-space correction operator (e.g.,
        :class:`~qtmg.basis.coarse_solve.CoarsePreconditioner`).
    mode : str, optional
        How ``smoother`` and ``coarse`` are combined:

        - ``"vcycle"`` (default): pre-smooth, coarse correction,
          post-smooth (``[smoother, coarse, smoother]``).
        - ``"multiplicative"``: pre-smooth then coarse correction
          (``[smoother, coarse]``).
        - ``"coarse_first"``: coarse correction then post-smooth
          (``[coarse, smoother]``).
        - ``"additive"``: weighted sum ``w_0 * smoother + w_1 * coarse``.
    weights : tuple[float, float], optional
        Weights for ``mode="additive"``. Ignored for multiplicative
        modes (raises ``ValueError`` if supplied with non-additive
        modes).
    dtype : data-type, optional
        Optional operator data type.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed execution. If ``None``,
        inferred from ``smoother`` and ``coarse``.

    Returns
    -------
    AdditivePreconditioner or MultiplicativePreconditioner
        The composed two-level preconditioner.

    """
    if mode not in _TWO_LEVEL_MODES:
        raise ValueError(f"mode must be one of {_TWO_LEVEL_MODES}, got '{mode}'.")
    if mode != "additive" and weights is not None:
        raise ValueError("weights is only valid when mode='additive'.")

    if mode == "vcycle":
        return MultiplicativePreconditioner(
            [smoother, coarse, smoother], dtype=dtype, comm=comm
        )
    if mode == "multiplicative":
        return MultiplicativePreconditioner([smoother, coarse], dtype=dtype, comm=comm)
    if mode == "coarse_first":
        return MultiplicativePreconditioner([coarse, smoother], dtype=dtype, comm=comm)
    return AdditivePreconditioner(
        [smoother, coarse], weights=weights, dtype=dtype, comm=comm
    )
