# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes our `eigh` bindings."""

import numpy as np

from qttools import NDArray, xp
from qttools.kernels import linalg
from qttools.utils.gpu_utils import get_any_location, get_array_module_name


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

    if xp_eigh.__name__ == "cupy":
        r_inv = linalg.inv(r)
    else:
        r_inv = xp_eigh.linalg.inv(r)

    r_inv_h = r_inv.swapaxes(-2, -1).conj()
    a_hat = r_inv @ A @ r_inv_h
    a_hat = 0.5 * (a_hat + a_hat.swapaxes(-2, -1).conj())
    w, y = xp_eigh.linalg.eigh(a_hat)
    v = r_inv_h @ y

    return w, v


def eigh(
    A: NDArray,
    B: NDArray | None = None,
    compute_module: str | None = None,
    output_module: str | None = None,
    use_pinned_memory: bool = True,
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
            w, v = _eigh(A, B, np)
        elif compute_module == "cupy":
            w, v = _eigh(A, B, xp)
        else:
            raise ValueError(
                f"compute_module must be 'numpy' or 'cupy', got '{compute_module}'."
            )

    return (
        get_any_location(w, output_module, use_pinned_memory=use_pinned_memory),
        get_any_location(v, output_module, use_pinned_memory=use_pinned_memory),
    )
