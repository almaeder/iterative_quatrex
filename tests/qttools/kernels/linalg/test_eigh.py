# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import numpy as np
import pytest
import scipy

from qttools import xp
from qttools.kernels import linalg
from qttools.utils.gpu_utils import get_device, get_host


def test_eigh(
    n: int,
    compute_module: str,
    input_module: str,
    output_module: str,
    use_pinned_memory: bool,
):
    """Tests standard Hermitian eigh."""
    if xp.__name__ == "numpy" and (
        compute_module == "cupy" or output_module == "cupy" or input_module == "cupy"
    ):
        return

    rng = np.random.default_rng(0)
    A = rng.random((n, n)) + 1j * rng.random((n, n))
    A = 0.5 * (A + A.conj().swapaxes(-1, -2))

    if input_module == "cupy":
        A = get_device(A)

    w, v = linalg.eigh(
        A,
        compute_module=compute_module,
        output_module=output_module,
        use_pinned_memory=use_pinned_memory,
    )

    w = get_host(w)
    v = get_host(v)
    A = get_host(A)

    w_ref = scipy.linalg.eigvalsh(A)
    np.testing.assert_allclose(np.sort(w), np.sort(w_ref), atol=1e-10)
    np.testing.assert_allclose(A @ v, v * w[None, :], atol=1e-10)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-10)


def test_eigh_batched(
    n: int,
    batch_shape: tuple[int, ...],
    compute_module: str,
    input_module: str,
    output_module: str,
    use_pinned_memory: bool,
):
    """Tests batched standard Hermitian eigh."""
    if xp.__name__ == "numpy" and (
        compute_module == "cupy" or output_module == "cupy" or input_module == "cupy"
    ):
        return

    rng = np.random.default_rng(1)
    A = rng.random((*batch_shape, n, n)) + 1j * rng.random((*batch_shape, n, n))
    A = 0.5 * (A + A.conj().swapaxes(-1, -2))

    if input_module == "cupy":
        A = get_device(A)

    w, v = linalg.eigh(
        A,
        compute_module=compute_module,
        output_module=output_module,
        use_pinned_memory=use_pinned_memory,
    )

    assert w.shape == (*batch_shape, n)
    assert v.shape == (*batch_shape, n, n)

    w = get_host(w)
    v = get_host(v)
    A = get_host(A)

    w_ref = np.linalg.eigvalsh(A)
    np.testing.assert_allclose(np.sort(w, axis=-1), np.sort(w_ref, axis=-1), atol=1e-10)
    np.testing.assert_allclose(A @ v, v * w[..., None, :], atol=1e-10)
    np.testing.assert_allclose(
        v.conj().swapaxes(-2, -1) @ v,
        np.broadcast_to(np.eye(n), (*batch_shape, n, n)),
        atol=1e-10,
    )


def test_eigh_generalized(
    n: int,
    compute_module: str,
    input_module: str,
    output_module: str,
    use_pinned_memory: bool,
):
    """Tests generalized Hermitian eigh: A v = w B v with V^H B V = I."""
    if xp.__name__ == "numpy" and (
        compute_module == "cupy" or output_module == "cupy" or input_module == "cupy"
    ):
        return

    rng = np.random.default_rng(2)
    A = rng.random((n, n)) + 1j * rng.random((n, n))
    B = rng.random((n, n)) + 1j * rng.random((n, n))
    A = 0.5 * (A + A.conj().swapaxes(-1, -2))
    B = 0.5 * (B + B.conj().swapaxes(-1, -2)) + n * np.eye(n)

    if input_module == "cupy":
        A = get_device(A)
        B = get_device(B)

    w, v = linalg.eigh(
        A,
        B=B,
        compute_module=compute_module,
        output_module=output_module,
        use_pinned_memory=use_pinned_memory,
    )

    w = get_host(w)
    v = get_host(v)
    A = get_host(A)
    B = get_host(B)

    w_ref = scipy.linalg.eigvalsh(A, b=B)
    np.testing.assert_allclose(np.sort(w), np.sort(w_ref), atol=1e-10)
    np.testing.assert_allclose(A @ v, (B @ v) * w[None, :], atol=1e-10)
    np.testing.assert_allclose(v.conj().T @ B @ v, np.eye(n), atol=1e-10)


def test_eigh_generalized_batched(
    n: int,
    batch_shape: tuple[int, ...],
    compute_module: str,
    input_module: str,
    output_module: str,
    use_pinned_memory: bool,
):
    """Tests batched generalized Hermitian eigh."""
    if xp.__name__ == "numpy" and (
        compute_module == "cupy" or output_module == "cupy" or input_module == "cupy"
    ):
        return

    rng = np.random.default_rng(3)
    A = rng.random((*batch_shape, n, n)) + 1j * rng.random((*batch_shape, n, n))
    B = rng.random((*batch_shape, n, n)) + 1j * rng.random((*batch_shape, n, n))
    A = 0.5 * (A + A.conj().swapaxes(-1, -2))
    B = 0.5 * (B + B.conj().swapaxes(-1, -2)) + n * np.eye(n)

    if input_module == "cupy":
        A = get_device(A)
        B = get_device(B)

    w, v = linalg.eigh(
        A,
        B=B,
        compute_module=compute_module,
        output_module=output_module,
        use_pinned_memory=use_pinned_memory,
    )

    assert w.shape == (*batch_shape, n)
    assert v.shape == (*batch_shape, n, n)

    w = get_host(w)
    v = get_host(v)
    A = get_host(A)
    B = get_host(B)

    np.testing.assert_allclose(A @ v, (B @ v) * w[..., None, :], atol=1e-10)
    np.testing.assert_allclose(
        v.conj().swapaxes(-2, -1) @ B @ v,
        np.broadcast_to(np.eye(n), (*batch_shape, n, n)),
        atol=1e-10,
    )


def test_eigh_generalized_non_spd_raises():
    """Generalized eigh raises LinAlgError on non-SPD B on both CPU and GPU."""
    a = xp.eye(4, dtype=xp.complex128)
    b = xp.diag(xp.asarray([1.0, 1.0, 1.0, -0.1], dtype=xp.complex128))
    with pytest.raises(xp.linalg.LinAlgError):
        linalg.eigh(a, B=b)
