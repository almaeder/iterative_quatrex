# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes our `eigh` bindings."""

import numpy as np

from qttools import NDArray, xp
from qttools.kernels import linalg
from qttools.utils.gpu_utils import get_any_location, get_array_module_name


def _eigh_2d(
    a_box: list[NDArray],
    b_box: list[NDArray],
    xp_eigh,
    *,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
) -> tuple[NDArray, NDArray]:
    """Compute eigenvalues and eigenvectors of a 2D Hermitian generalized EVP.

    Uses triangular solves (``solve_triangular``) instead of explicitly
    inverting the Cholesky factor :math:`R`, avoiding general LU
    inversion workspace and keeping peak memory bounded for large
    matrices.

    """
    if xp_eigh.__name__ == "cupy":
        from cupyx.scipy.linalg import solve_triangular
    else:
        from scipy.linalg import solve_triangular

    b = b_box.pop()
    r = xp_eigh.linalg.cholesky(b)
    if xp_eigh.__name__ == "cupy" and not bool(xp_eigh.all(xp_eigh.isfinite(r))):
        raise xp_eigh.linalg.LinAlgError(
            "Matrix B is not positive definite (Cholesky produced non-finite values)."
        )
    if overwrite_b:
        del b

    a = a_box.pop()
    a_hat = solve_triangular(r, a, lower=True, check_finite=False)
    if overwrite_a:
        del a

    if xp_eigh.iscomplexobj(a_hat):
        xp_eigh.conjugate(a_hat, out=a_hat)
    a_hat = xp_eigh.asfortranarray(a_hat.T)
    a_hat = solve_triangular(r, a_hat, lower=True, overwrite_b=True, check_finite=False)

    if xp_eigh.iscomplexobj(a_hat):
        a_hat_h = a_hat.conj().T
    else:
        a_hat_h = a_hat.T.copy()
    a_hat += a_hat_h
    a_hat *= 0.5
    del a_hat_h

    w, y = xp_eigh.linalg.eigh(a_hat)
    del a_hat

    v = solve_triangular(
        r, y, lower=True, trans="C", overwrite_b=True, check_finite=False
    )
    del r, y

    return w, v


def _eigh(
    A: NDArray,
    B: NDArray,
    xp_eigh,
) -> tuple[NDArray, NDArray]:
    """Compute eigenvalues and eigenvectors of a Hermitian generalized EVP.

    Solves :math:`A v = \\lambda B v` via Cholesky reduction
    :math:`B = R R^H`, :math:`\\hat{A} = R^{-1} A R^{-H}`, and
    back-transformation :math:`V = R^{-H} Y` so that :math:`V^H B V = I`.

    Parameters
    ----------
    A : NDArray
        A complex or real symmetric or Hermitian matrix of shape
        ``(..., n, n)``.
    B : NDArray
        A complex or real symmetric or Hermitian positive-definite
        matrix of shape ``(..., n, n)``.
    xp_eigh : module
        The array module (``numpy`` or ``cupy``) on which to compute.

    Returns
    -------
    w : NDArray
        The eigenvalues in ascending order, shape ``(..., n)``.
    v : NDArray
        The :math:`B`-orthonormal eigenvectors as columns, shape
        ``(..., n, n)``.

    """
    r = xp_eigh.linalg.cholesky(B)
    if xp_eigh.__name__ == "cupy" and not bool(xp_eigh.all(xp_eigh.isfinite(r))):
        raise xp_eigh.linalg.LinAlgError(
            "Matrix B is not positive definite (Cholesky produced non-finite values)."
        )

    if xp_eigh.__name__ == "cupy":
        r_inv = linalg.inv(r)
    else:
        r_inv = xp_eigh.linalg.inv(r)
    del r

    r_inv_h = r_inv.swapaxes(-2, -1).conj()
    tmp = r_inv @ A
    del r_inv

    a_hat = tmp @ r_inv_h
    del tmp

    a_hat_h = a_hat.swapaxes(-2, -1).conj().copy()
    a_hat += a_hat_h
    a_hat *= 0.5
    del a_hat_h

    w, y = xp_eigh.linalg.eigh(a_hat)
    del a_hat

    v = r_inv_h @ y
    del r_inv_h, y

    return w, v


def eigh(
    A: NDArray,
    B: NDArray | None = None,
    compute_module: str | None = None,
    output_module: str | None = None,
    use_pinned_memory: bool = True,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
) -> tuple[NDArray, NDArray]:
    """Compute eigenvalues and eigenvectors of a Hermitian (generalized) EVP.

    Solves :math:`A v = \\lambda v` (when ``B is None``) or
    :math:`A v = \\lambda B v` (when ``B`` is Hermitian positive
    definite).

    Parameters
    ----------
    A : NDArray
        A complex or real symmetric or Hermitian matrix of shape
        ``(..., n, n)``.
    B : NDArray, optional
        A complex or real symmetric or Hermitian positive-definite
        matrix of shape ``(..., n, n)``. If omitted, the identity matrix
        is assumed.
    compute_module : str, optional
        The location where to compute the eigendecomposition
        (``"numpy"`` or ``"cupy"``). If ``None``, defaults to the input
        array's module.
    output_module : str, optional
        The location where to store the resulting eigenvalues and
        eigenvectors (``"numpy"`` or ``"cupy"``). If ``None``, defaults
        to the input array's module.
    use_pinned_memory : bool, optional
        Whether to use pinned memory if cupy is used. Default is
        ``True``.
    overwrite_a : bool, optional
        If ``True``, allows releasing or overwriting ``A`` during the
        solve to reduce peak memory. Default is ``False``.
    overwrite_b : bool, optional
        If ``True``, allows releasing or overwriting ``B`` during the
        solve to reduce peak memory. Default is ``False``.

    Returns
    -------
    w : NDArray
        The eigenvalues in ascending order, shape ``(..., n)``.
    v : NDArray
        The eigenvectors as columns (orthonormal, or :math:`B`-orthonormal
        when ``B`` is provided), shape ``(..., n, n)``.

    """
    input_module = get_array_module_name(A)

    if B is not None and input_module != get_array_module_name(B):
        raise ValueError("Input arrays must be at the same location.")

    if compute_module is None:
        compute_module = input_module

    if output_module is None:
        output_module = input_module

    if xp.__name__ == "numpy" and (
        compute_module == "cupy" or output_module == "cupy" or input_module == "cupy"
    ):
        raise ValueError("Cannot do gpu computation with numpy as xp.")

    A = get_any_location(A, compute_module, use_pinned_memory=use_pinned_memory)

    if B is None:
        if compute_module == "numpy":
            w, v = np.linalg.eigh(A)
        elif compute_module == "cupy":
            w, v = xp.linalg.eigh(A)
        else:
            raise ValueError(
                f"compute_module must be 'numpy' or 'cupy', got '{compute_module}'."
            )
    else:
        B = get_any_location(B, compute_module, use_pinned_memory=use_pinned_memory)

        if compute_module == "numpy":
            xp_eigh = np
        elif compute_module == "cupy":
            xp_eigh = xp
        else:
            raise ValueError(
                f"compute_module must be 'numpy' or 'cupy', got '{compute_module}'."
            )

        if A.ndim == 2:
            a_box = [A]
            b_box = [B]
            del A, B
            w, v = _eigh_2d(
                a_box,
                b_box,
                xp_eigh,
                overwrite_a=overwrite_a,
                overwrite_b=overwrite_b,
            )
        else:
            w, v = _eigh(A, B, xp_eigh)

    return (
        get_any_location(w, output_module, use_pinned_memory=use_pinned_memory),
        get_any_location(v, output_module, use_pinned_memory=use_pinned_memory),
    )
