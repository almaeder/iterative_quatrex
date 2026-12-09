# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Python binding for the distributed STRUMPACK sparse solver."""

from __future__ import annotations

import ctypes
import os
import pathlib
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import numpy as np
from mpi4py import MPI

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import get_array_module_name
from qttools.wave_function_solver.solver import MATRIX_PROPERTIES, SolverState, WFSolver

profiler = Profiler()

_ERR_PATTERN = -1001
_ERR_NOFACTOR = -1002
_ERR_ALLOC = -1003
_ERR_DIST = -1004
_ERR_OVERFLOW = -1005
_ERR_NOT_ANALYZED = -1006

# Positive return codes are STRUMPACK_RETURN_CODE values.
_STRUMPACK_CODES = {
    1: "MATRIX_NOT_SET",
    2: "REORDERING_ERROR",
    3: "ZERO_PIVOT",
    4: "NO_CONVERGENCE",
    5: "INACCURATE_INERTIA",
}


def _load_shim() -> ctypes.CDLL | None:
    """Loads the STRUMPACK C shim library (see ``strumpack_shim.c``)."""
    candidates = []
    env = os.environ.get("QTTOOLS_STRUMPACK_SHIM")
    if env:
        candidates.append(env)
    for name in ["libqt_strumpack_shim.so"]:
        candidates.append(str(pathlib.Path(__file__).with_name(name)))
        candidates.append(name)

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue

        try:
            lib.qt_create.argtypes = [
                ctypes.c_int,  # is_complex
                ctypes.c_int,  # use64 (64-bit indices)
                ctypes.c_int,  # Fortran MPI communicator
                ctypes.c_char_p,  # STRUMPACK command line flags
            ]
            lib.qt_create.restype = ctypes.c_void_p

            lib.qt_set_option.argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_char_p,  # name
                ctypes.c_char_p,  # value
            ]
            lib.qt_set_option.restype = ctypes.c_int

            matrix_argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_longlong,  # n
                ctypes.c_longlong,  # m_loc
                ctypes.c_longlong,  # fst_row
                ctypes.c_longlong,  # nnz_loc
                ctypes.c_void_p,  # nzval
                ctypes.c_void_p,  # colind
                ctypes.c_void_p,  # rowptr
            ]
            lib.qt_analyze.argtypes = matrix_argtypes
            lib.qt_analyze.restype = ctypes.c_int

            lib.qt_factorize.argtypes = matrix_argtypes
            lib.qt_factorize.restype = ctypes.c_int

            lib.qt_solve.argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_void_p,  # b (input)
                ctypes.c_void_p,  # x (output)
                ctypes.c_int,  # ld
                ctypes.c_int,  # nrhs
            ]
            lib.qt_solve.restype = ctypes.c_int

            lib.qt_reset.argtypes = [ctypes.c_void_p]
            lib.qt_reset.restype = None

            lib.qt_destroy.argtypes = [ctypes.c_void_p]
            lib.qt_destroy.restype = None
        except AttributeError:
            continue

        return lib
    return None


_lib = _load_shim()
strumpack_available = _lib is not None


def _ptr(arr: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


class Strumpack(WFSolver):
    """Wavefunction solver using the distributed STRUMPACK sparse solver.

    Supports real (``float64``) and complex (``complex128``) systems.
    Index width (32-bit or 64-bit) is selected automatically at runtime
    during :meth:`analyze`.

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Must be ``float64`` or
        ``complex128``. Default is ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. The
        solver performs a general sparse LU factorization, so this is
        validated against :data:`MATRIX_PROPERTIES` but not exploited.
        Default is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix. STRUMPACK only supports
        ``"full"``. Default is ``"full"``.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with ``local_rows``.
    local_rows : tuple[int, int], optional
        Exclusive ``(start_row, end_row)`` range owned by this rank for
        distributed solves. Must be provided together with ``comm``.
    strumpack_options : Mapping[str, int | float | str | bool], optional
        STRUMPACK options to set on the solver. Values may be bools,
        ints, floats, or enum names (case-insensitive). Supported names:

        - choices: ``Compression`` (``NONE``, ``HSS``, ``BLR``,
          ``HODLR``, ``BLR_HODLR``, ``ZFP_BLR_HODLR``, ``LOSSLESS``,
          ``LOSSY``), ``ReorderingMethod`` (``METIS``, ``PARMETIS``,
          ``SCOTCH``, ``PTSCOTCH``, ``RCM``, ``GEOMETRIC``, ``AMD``,
          ``MMD``, ``AND``, ``MLF``, ``SPECTRAL``, ``NATURAL``),
          ``Matching``, ``KrylovSolver`` (``AUTO``, ``DIRECT``,
          ``REFINE``, ``PREC_GMRES``, ``GMRES``, ``PREC_BICGSTAB``,
          ``BICGSTAB``), ``GramSchmidt``
        - booleans: ``UseGPU``, ``MetisNodeNDP``, ``SymmetricPattern``,
          ``UseMatsolve``
        - integers: ``MaxIt``, ``GMRESRestart``, ``NDParam``,
          ``CompressionMinSepSize``, ``CompressionMinFrontSize``,
          ``CompressionLeafSize``, ``CompressionButterflyLevels``,
          ``CompressionLossyPrecision``
        - floats: ``RelTol``, ``AbsTol``, ``CompressionRelTol``,
          ``CompressionAbsTol``

        ``UseMatsolve=True`` solves all right-hand sides in one
        ``STRUMPACK_matsolve`` call instead of one ``STRUMPACK_solve``
        per column.
    strumpack_args : str or Sequence[str], optional
        Raw STRUMPACK command-line flags (e.g., ``"--sp_enable_gpu"``),
        parsed before ``strumpack_options`` are applied (which take
        precedence).

    """

    supports_analysis: bool = True
    supports_factorization: bool = True
    supports_distributed: bool = True
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = (
        xp.dtype("float64"),
        xp.dtype("complex128"),
    )
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full",)

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        strumpack_options: Mapping[str, int | float | str | bool] | None = None,
        strumpack_args: str | Sequence[str] | None = None,
    ) -> None:
        """Initializes the STRUMPACK solver."""
        if not strumpack_available:
            raise ImportError(
                "The STRUMPACK shim library (libqt_strumpack_shim.so) is not available."
            )

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        self._host_dtype = np.dtype(self.matrix_dtype.name)
        self._is_complex = bool(self._host_dtype == np.complex128)
        self._mpi_comm = comm._mpi_comm if self._distributed else MPI.COMM_SELF

        self._options = {
            k: self._option_to_str(v) for k, v in (strumpack_options or {}).items()
        }
        if isinstance(strumpack_args, str):
            self._args = strumpack_args
        else:
            self._args = " ".join(strumpack_args) if strumpack_args else ""

        self._handle: int | None = None
        self._int_dtype: type | None = None
        self._m_loc: int | None = None
        self._strumpack_device: int | None = None

    @contextmanager
    def _preserve_cuda_device(self) -> Iterator[None]:
        """Preserves CuPy's active CUDA device across STRUMPACK C calls.

        ``STRUMPACK_init`` calls ``cudaSetDevice`` internally on GPU
        builds, which can switch the active device away from the
        caller's CuPy device. This context manager switches to
        STRUMPACK's device for the duration of the C call and restores
        the caller's active device afterward.
        """
        if xp.__name__ != "cupy":
            yield
            return

        caller_dev = xp.cuda.runtime.getDevice()
        try:
            if (
                self._strumpack_device is not None
                and self._strumpack_device != caller_dev
            ):
                xp.cuda.runtime.setDevice(self._strumpack_device)
            yield
        finally:
            if xp.cuda.runtime.getDevice() != caller_dev:
                xp.cuda.runtime.setDevice(caller_dev)

    @staticmethod
    def _option_to_str(value: int | float | str | bool) -> str:
        if isinstance(value, bool):
            return "YES" if value else "NO"
        return str(value)

    def _apply_options(self, handle: int) -> None:
        errors = {
            -1: "unknown option",
            -2: "invalid value",
            -3: "managed by the solver and cannot be set",
        }
        for name, value in self._options.items():
            rc = _lib.qt_set_option(handle, name.encode(), value.encode())
            if rc != 0:
                _lib.qt_destroy(handle)
                raise ValueError(
                    f"STRUMPACK option {name}={value!r}: "
                    f"{errors.get(rc, f'error {rc}')}."
                )

    def _get_handle(self, n: int, nnz_global: int) -> int:
        # Collective: all ranks agree on the index width since nnz_global
        # is allreduced.
        use64 = max(n, nnz_global) >= 2**31 - 1

        if self._handle is not None and self._int_dtype is np.int32 and use64:
            with self._preserve_cuda_device():
                _lib.qt_destroy(self._handle)
            self._handle = None
            self._int_dtype = None
            self._strumpack_device = None

        if self._handle is None:
            with self._preserve_cuda_device():
                handle = _lib.qt_create(
                    int(self._is_complex),
                    int(use64),
                    self._mpi_comm.py2f(),
                    self._args.encode(),
                )
                if not handle:
                    raise RuntimeError("STRUMPACK handle creation failed.")
                if xp.__name__ == "cupy":
                    self._strumpack_device = xp.cuda.runtime.getDevice()
                self._apply_options(handle)
            self._handle = handle
            self._int_dtype = np.int64 if use64 else np.int32
        return self._handle

    def _prepare_csr(
        self, a: sparse.spmatrix
    ) -> tuple[sparse.csr_matrix, int, int, int]:
        """Validates ``a``, transfers it to host if on GPU, and sorts indices."""
        if not sparse.isspmatrix_csr(a):
            raise ValueError(
                f"STRUMPACK requires a CSR matrix, got {type(a).__name__}."
            )

        if get_array_module_name(a.data) == "cupy":
            a = a.get()

        m_loc, n = a.shape
        if self._local_rows is not None:
            start, stop = self._local_rows
            if m_loc != stop - start:
                raise ValueError(
                    f"Matrix a has {m_loc} rows, but local_rows spans {stop - start}."
                )
            fst_row = start
        else:
            if m_loc != n:
                raise ValueError(
                    f"Without a communicator, matrix a must be square, got {a.shape}."
                )
            fst_row = 0

        if not a.has_sorted_indices:
            a = a.copy()
            a.sort_indices()

        return a, n, m_loc, fst_row

    def _check_info(self, info: int, phase: str) -> None:
        if info == 0:
            return
        if info == _ERR_PATTERN:
            raise ValueError(
                "Sparsity pattern changed since the last analyze() call. "
                "Call analyze(a) again before factorize(a)."
            )
        if info == _ERR_NOT_ANALYZED:
            raise RuntimeError(
                "STRUMPACK must be analyzed before factorizing. Call analyze(a) first."
            )
        if info == _ERR_NOFACTOR:
            raise RuntimeError(
                "STRUMPACK must be factorized before solving. "
                "Call analyze(a) and factorize(a) first."
            )
        if info == _ERR_DIST:
            raise ValueError(
                "Row blocks are not contiguous and ordered by rank "
                "(rank r must own rows [local_rows[0], local_rows[1]) and the "
                "blocks must tile 0..n-1 in rank order)."
            )
        if info == _ERR_ALLOC:
            raise RuntimeError(f"STRUMPACK {phase} failed: allocation error.")
        if info == _ERR_OVERFLOW:
            raise OverflowError(f"STRUMPACK {phase} failed: 32-bit index overflow.")
        raise RuntimeError(
            f"STRUMPACK {phase} failed with info={info} "
            f"({_STRUMPACK_CODES.get(info, 'unknown')})."
        )

    def _analyze(self, a: sparse.csr_matrix) -> None:
        """Performs symbolic reordering/analysis of the CSR matrix ``a``."""
        with profiler.profile_range(
            label="STRUMPACK: analysis", level="default", comm=self._comm
        ):
            a_host, n, m_loc, fst_row = self._prepare_csr(a)
            nnz_global = int(self._mpi_comm.allreduce(int(a_host.nnz)))
            handle = self._get_handle(n, nnz_global)
            int_dtype = self._int_dtype

            data = np.ascontiguousarray(a_host.data, dtype=self._host_dtype)
            indices = np.ascontiguousarray(a_host.indices, dtype=int_dtype)
            indptr = np.ascontiguousarray(a_host.indptr, dtype=int_dtype)

            with self._preserve_cuda_device():
                info = _lib.qt_analyze(
                    handle,
                    n,
                    m_loc,
                    fst_row,
                    a_host.nnz,
                    _ptr(data),
                    _ptr(indices),
                    _ptr(indptr),
                )
            if info != 0:
                self._state = SolverState.UNINITIALIZED
                self._m_loc = None
                self._check_info(info, "analysis")

            self._m_loc = m_loc

    def _factorize(self, a: sparse.csr_matrix) -> None:
        """Performs numerical factorization of the CSR matrix ``a``."""
        with profiler.profile_range(
            label="STRUMPACK: factorization", level="default", comm=self._comm
        ):
            a_host, n, m_loc, fst_row = self._prepare_csr(a)
            int_dtype = self._int_dtype

            data = np.ascontiguousarray(a_host.data, dtype=self._host_dtype)
            indices = np.ascontiguousarray(a_host.indices, dtype=int_dtype)
            indptr = np.ascontiguousarray(a_host.indptr, dtype=int_dtype)

            with self._preserve_cuda_device():
                info = _lib.qt_factorize(
                    self._handle,
                    n,
                    m_loc,
                    fst_row,
                    a_host.nnz,
                    _ptr(data),
                    _ptr(indices),
                    _ptr(indptr),
                )
            if info != 0:
                if info != _ERR_PATTERN:
                    self._state = SolverState.ANALYZED
                self._check_info(info, "factorization")

    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized sparse linear system for ``b``."""
        with profiler.profile_range(
            label="STRUMPACK: solve", level="default", comm=self._comm
        ):
            b_on_gpu = get_array_module_name(b) == "cupy"
            b_host = b.get() if b_on_gpu else np.asarray(b)

            m_loc = self._m_loc
            if b_host.shape[0] != m_loc:
                raise ValueError(
                    f"Right-hand side b has {b_host.shape[0]} local rows, "
                    f"expected {m_loc}."
                )

            b_shape = b_host.shape
            rhs = np.asfortranarray(b_host.reshape(m_loc, -1), dtype=self._host_dtype)
            nrhs = rhs.shape[1]
            x = np.empty((m_loc, nrhs), dtype=self._host_dtype, order="F")
            ld = max(m_loc, 1)

            with self._preserve_cuda_device():
                info = _lib.qt_solve(
                    self._handle,
                    _ptr(rhs),
                    _ptr(x),
                    ld,
                    nrhs,
                )
            if info != 0:
                if info != 4:  # NO_CONVERGENCE keeps factorization valid
                    self._state = SolverState.ANALYZED
                self._check_info(info, "solve")

            x = x.reshape(b_shape)
            if b_on_gpu:
                with b.device:
                    return xp.asarray(x)
            return x

    def _reset(self) -> None:
        """Deletes cached factors and matrix buffers while keeping the handle."""
        if getattr(self, "_handle", None) is not None:
            with self._preserve_cuda_device():
                _lib.qt_reset(self._handle)
        self._m_loc = None

    def close(self) -> None:
        """Frees all STRUMPACK resources (collective)."""
        if getattr(self, "_handle", None) is not None:
            with self._preserve_cuda_device():
                _lib.qt_destroy(self._handle)
            self._handle = None
        self._int_dtype = None
        self._m_loc = None
        self._strumpack_device = None
        self._state = SolverState.UNINITIALIZED

    def __del__(self) -> None:
        # Destruction is collective, so it must not happen implicitly at GC
        # time (ranks could deadlock). Only warn.
        if getattr(self, "_handle", None) is not None:
            warnings.warn(
                "Strumpack was not closed; call close() before MPI_Finalize.",
                ResourceWarning,
            )
