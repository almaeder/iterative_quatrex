# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Composable preconditioner pipelines (additive, multiplicative, V-cycle)."""

from collections.abc import Sequence

from qttools import NDArray, sparse, xp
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


def _preprocess_unique(operators: Sequence[LinearOperator], a: sparse.spmatrix) -> None:
    """Calls ``preprocess(a)`` once per unique operator instance that supports it."""
    seen: set[int] = set()
    for op in operators:
        op_id = id(op)
        if op_id in seen:
            continue
        seen.add(op_id)
        preprocess_fn = getattr(op, "preprocess", None)
        if callable(preprocess_fn):
            preprocess_fn(a)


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

    """

    def __init__(
        self,
        operators: Sequence[LinearOperator],
        weights: Sequence[float] | None = None,
        *,
        dtype=None,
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

    @profiler.profile(label="AdditivePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix) -> None:
        """Preprocesses every unique component operator that defines ``preprocess``."""
        if a.shape != self.shape:
            raise ValueError(f"Expected matrix of shape {self.shape}, got {a.shape}.")
        _preprocess_unique(self.operators, a)

    @profiler.profile(label="AdditivePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        x = xp.asarray(x, dtype=self.dtype)
        y = xp.zeros(x.shape, dtype=self.dtype)
        for weight, op in zip(self.weights, self.operators):
            if weight == 0.0:
                continue
            y += weight * (op @ x)
        return y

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

    """

    def __init__(
        self,
        operators: Sequence[LinearOperator],
        *,
        dtype=None,
    ) -> None:
        ops, shape, resolved_dtype = _validate_operators(operators, dtype)
        super().__init__(dtype=resolved_dtype, shape=shape)
        self.operators = ops
        self._a: sparse.spmatrix | LinearOperator | None = None

    @profiler.profile(label="MultiplicativePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | LinearOperator) -> None:
        """Stores the system matrix ``a`` and preprocesses unique stage operators."""
        if a.shape != self.shape:
            raise ValueError(f"Expected matrix of shape {self.shape}, got {a.shape}.")
        self._a = a
        _preprocess_unique(self.operators, a)

    @profiler.profile(label="MultiplicativePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if self._a is None:
            raise RuntimeError(
                "MultiplicativePreconditioner must be preprocessed before applying."
            )

        r = xp.asarray(x, dtype=self.dtype)
        z = self.operators[0] @ r
        for op in self.operators[1:]:
            z = z + op @ (r - self._a @ z)
        return z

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
        return MultiplicativePreconditioner([smoother, coarse, smoother], dtype=dtype)
    if mode == "multiplicative":
        return MultiplicativePreconditioner([smoother, coarse], dtype=dtype)
    if mode == "coarse_first":
        return MultiplicativePreconditioner([coarse, smoother], dtype=dtype)
    return AdditivePreconditioner([smoother, coarse], weights=weights, dtype=dtype)
