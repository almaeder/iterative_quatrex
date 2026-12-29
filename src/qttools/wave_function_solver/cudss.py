# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes the cuDSS wave function solver."""

try:
    import ctypes

    import cupy as cp
    import nvmath
    from nvmath.bindings import cudss

    cudss_matrix_properties = {
        "symmetric_positive_definite": cudss.MatrixType.SPD,
        "symmetric_indefinite": cudss.MatrixType.SYMMETRIC,
        "hermitian_positive_definite": cudss.MatrixType.HPD,
        "hermitian_indefinite": cudss.MatrixType.HERMITIAN,
        "general": cudss.MatrixType.GENERAL,
    }

    cudss_matrix_views = {
        "full": cudss.MatrixViewType.FULL,
        "upper": cudss.MatrixViewType.UPPER,
        "lower": cudss.MatrixViewType.LOWER,
    }

    cudss_value_types = {
        cp.dtype("float32"): nvmath.CudaDataType.CUDA_R_32F,
        cp.dtype("float64"): nvmath.CudaDataType.CUDA_R_64F,
        cp.dtype("complex64"): nvmath.CudaDataType.CUDA_C_32F,
        cp.dtype("complex128"): nvmath.CudaDataType.CUDA_C_64F,
    }

    cudss_reordering_algs = {
        "default": cudss.ReorderingAlg.DEFAULT,
        "btf_colamd": cudss.ReorderingAlg.BTF_COLAMD,
        "colamd": cudss.ReorderingAlg.COLAMD,
        "amd": cudss.ReorderingAlg.AMD,
        "nested_dissection": cudss.ReorderingAlg.NESTED_DISSECTION,
        "none": cudss.ReorderingAlg.NONE,
    }

    NAME_LEN = 64

    ALLOC = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_void_p,
    )
    FREE = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    )

    class DeviceMemHandler(ctypes.Structure):
        _fields_ = [
            ("ctx", ctypes.c_void_p),
            ("device_alloc", ALLOC),
            ("device_free", FREE),
            ("name", ctypes.c_char * NAME_LEN),
        ]

    _live: dict[int, tuple[object, int]] = {}
    _cudss_current_bytes: int = 0
    _cudss_peak_bytes: int = 0

    def _alloc(ctx, ptr_out, size, stream):
        global _cudss_current_bytes, _cudss_peak_bytes
        try:
            nbytes = int(size)
            with cp.cuda.ExternalStream(stream or 0):
                mem = cp.cuda.alloc(nbytes)
            _live[mem.ptr] = (mem, nbytes)
            _cudss_current_bytes += nbytes
            if _cudss_current_bytes > _cudss_peak_bytes:
                _cudss_peak_bytes = _cudss_current_bytes
            ptr_out[0] = mem.ptr
            return 0
        except Exception:
            return 1

    def _free(ctx, ptr, size, stream):
        global _cudss_current_bytes
        entry = _live.pop(ptr, None)
        if entry is not None:
            _cudss_current_bytes = max(0, _cudss_current_bytes - entry[1])
        return 0

    # If the callbacks are garbage collected, cuDSS will crash.
    _alloc_cb, _free_cb = ALLOC(_alloc), FREE(_free)
    _handler = DeviceMemHandler(None, _alloc_cb, _free_cb, b"cupy_pool")
    cudss_available = True

except ImportError:
    _cudss_current_bytes = 0
    _cudss_peak_bytes = 0
    cudss_available = False


import os
from pathlib import Path
from typing import Any

import numpy as np
from mpi4py import MPI

from qttools import NDArray, sparse, xp
from qttools.comm import comm as quatrex_comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.profiling.profiler import QTX_PROFILE_LEVEL
from qttools.utils.gpu_utils import get_array_module_name, synchronize_current_stream
from qttools.wave_function_solver.solver import (
    MATRIX_DTYPES,
    MATRIX_PROPERTIES,
    SolverState,
    WFSolver,
)

profiler = Profiler()

CUDSS_REORDERING_ALGS: tuple[str, ...] = (
    "default",
    "btf_colamd",
    "colamd",
    "amd",
    "nested_dissection",
    "none",
)


def _resolve_threading_lib(threading_lib: str | None) -> str | None:
    """Resolves the cuDSS host-threading library path."""
    if threading_lib is None:
        return os.getenv("CUDSS_THREADING_LIB")
    if threading_lib == "auto":
        env_lib = os.getenv("CUDSS_THREADING_LIB")
        if env_lib:
            return env_lib
        lib_dir = os.getenv("CUDSS_LIB_DIR")
        if lib_dir:
            matches = sorted(Path(lib_dir).glob("libcudss_mtlayer_gomp.so*"))
            if matches:
                return str(matches[0])
        return None
    return threading_lib


def get_cudss_memory_usage() -> tuple[int, int]:
    """Returns ``(current_bytes, peak_bytes)`` allocated via cuDSS's device handler."""
    return int(_cudss_current_bytes), int(_cudss_peak_bytes)


def reset_cudss_peak_memory() -> None:
    """Resets the cuDSS device handler peak counter to the current live usage."""
    global _cudss_peak_bytes
    _cudss_peak_bytes = _cudss_current_bytes


class cuDSS(WFSolver):
    """Wavefunction solver using NVIDIA's cuDSS library for sparse
    direct solves on GPUs.

    For distributed solves, the user must provide a communicator and the
    local row distribution. The communicator must be compatible with the
    cuDSS communication layer, which can be set via the ``CUDSS_COMM_LIB``
    environment variable. The local row distribution is specified as a
    tuple of the form ``(start_row, end_row)`` for each process.

    Note that even though cuDSS MGMN mode takes ``end_row`` to be
    inclusive, we use the exclusive convention in this solver to be
    consistent with Python slicing.

    To reuse symbolic analysis across multiple :meth:`factorize` calls,
    the ``indptr`` and ``indices`` device buffers of the CSR matrix must
    remain at the same memory addresses as when :meth:`analyze` was
    called (only ``a.data`` values may change).

    Parameters
    ----------
    matrix_dtype : xp.dtype or type or str, optional
        The data type of the system matrix. Default is
        ``xp.dtype("complex128")``.
    matrix_property : str, optional
        Symmetry and definiteness property of the system matrix. Default
        is ``"general"``.
    matrix_view : str, optional
        Sparsity view of the system matrix (``"full"``, ``"upper"``, or
        ``"lower"``). Default is ``"full"``.
    comm : _SubCommunicator, optional
        The communicator for distributed solves. Must be provided
        together with ``local_rows``.
    local_rows : tuple[int, int], optional
        Exclusive ``(start_row, end_row)`` range owned by this rank for
        distributed solves. Must be provided together with ``comm``.
    reordering_alg : str or None, optional
        Reordering algorithm passed to ``CUDSS_CONFIG_REORDERING_ALG``
        (one of ``"default"``, ``"btf_colamd"``, ``"colamd"``, ``"amd"``,
        ``"nested_dissection"``, or ``"none"``). If ``None``, cuDSS's
        default is used.
    nd_nlevels : int or None, optional
        Number of nested-dissection levels passed to
        ``CUDSS_CONFIG_ND_NLEVELS``. Must be ``>= 0`` if provided.
    host_nthreads : int or None, optional
        Number of host threads passed to ``CUDSS_CONFIG_HOST_NTHREADS``.
        Must be ``>= 1`` if provided.
    threading_lib : str or None, optional
        Path to the cuDSS host-threading layer shared library (e.g.,
        ``libcudss_mtlayer_gomp.so.1``), or ``"auto"`` to locate it from
        ``CUDSS_THREADING_LIB`` / ``CUDSS_LIB_DIR``. If ``None``, falls
        back to the ``CUDSS_THREADING_LIB`` environment variable.
    user_perm : np.ndarray or None, optional
        Optional 1D ``int32`` permutation array of length ``nrows_global``
        passed to ``CUDSS_DATA_USER_PERM`` to bypass cuDSS's internal
        reordering phase.
    user_nd_partition_tree : np.ndarray or None, optional
        Optional 1D ``int32`` nested-dissection partition tree array of
        length ``2**nd_nlevels - 1`` (bottom-up level order) passed to
        ``CUDSS_DATA_USER_ND_PARTITION_TREE``. Requires ``user_perm``.

    """

    supports_analysis: bool = True
    supports_factorization: bool = True
    supports_distributed: bool = True
    preferred_format: str = "csr"
    valid_dtypes: tuple[xp.dtype, ...] = MATRIX_DTYPES
    valid_properties: tuple[str, ...] = MATRIX_PROPERTIES
    valid_views: tuple[str, ...] = ("full", "upper", "lower")

    def __init__(
        self,
        matrix_dtype: xp.dtype | type | str = xp.complex128,
        matrix_property: str = "general",
        matrix_view: str = "full",
        comm: _SubCommunicator | None = None,
        local_rows: tuple[int, int] | None = None,
        reordering_alg: str | None = None,
        nd_nlevels: int | None = None,
        host_nthreads: int | None = None,
        threading_lib: str | None = None,
        user_perm: np.ndarray | None = None,
        user_nd_partition_tree: np.ndarray | None = None,
    ) -> None:
        """Initializes the cuDSS solver."""
        if not cudss_available:
            raise ImportError(
                "nvmath or its cudss bindings are not available. "
                "Please install them to use this solver."
            )

        super().__init__(
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            comm=comm,
            local_rows=local_rows,
        )

        self._mproperty = cudss_matrix_properties[self.matrix_property]
        self._mview = cudss_matrix_views[self.matrix_view]
        self._value_type = cudss_value_types[self.matrix_dtype]

        self._solver_handle = cudss.create()
        # Set the cudss memory handler to use CuPy's memory pool for
        # device allocations.
        cudss.set_device_mem_handler(self._solver_handle, ctypes.addressof(_handler))

        if user_nd_partition_tree is not None and user_perm is None:
            raise ValueError("user_nd_partition_tree requires user_perm to be set.")

        self._user_perm: np.ndarray | None = None
        if user_perm is not None:
            perm_arr = np.ascontiguousarray(user_perm, dtype=np.int32)
            if perm_arr.ndim != 1:
                raise ValueError(
                    f"user_perm must be a 1D array, got shape {perm_arr.shape}."
                )
            self._user_perm = perm_arr

        self._user_nd_partition_tree: np.ndarray | None = None
        if user_nd_partition_tree is not None:
            tree_arr = np.ascontiguousarray(user_nd_partition_tree, dtype=np.int32)
            if tree_arr.ndim != 1:
                raise ValueError(
                    f"user_nd_partition_tree must be a 1D array, got shape {tree_arr.shape}."
                )
            n_nodes = int(tree_arr.size)
            inferred_nlevels = (n_nodes + 1).bit_length() - 1
            if n_nodes < 1 or (1 << inferred_nlevels) - 1 != n_nodes:
                raise ValueError(
                    f"user_nd_partition_tree length must be 2**k - 1 for k >= 1, "
                    f"got {n_nodes}."
                )
            if nd_nlevels is None:
                nd_nlevels = inferred_nlevels
            elif int(nd_nlevels) != inferred_nlevels:
                raise ValueError(
                    f"nd_nlevels ({nd_nlevels}) does not match "
                    f"user_nd_partition_tree length {n_nodes} "
                    f"(expected nlevels={inferred_nlevels})."
                )
            self._user_nd_partition_tree = tree_arr

        self._solver_config = cudss.config_create()

        if reordering_alg is not None:
            alg_key = reordering_alg.strip().lower()
            if alg_key not in cudss_reordering_algs:
                raise ValueError(
                    f"Unsupported cuDSS reordering_alg '{reordering_alg}'. "
                    f"Must be one of {CUDSS_REORDERING_ALGS}."
                )
            val = np.array([int(cudss_reordering_algs[alg_key])], dtype=np.int32)
            cudss.config_set(
                self._solver_config,
                cudss.ConfigParam.REORDERING_ALG,
                val.ctypes.data,
                val.nbytes,
            )

        if nd_nlevels is not None:
            if int(nd_nlevels) < 0:
                raise ValueError(f"nd_nlevels must be >= 0, got {nd_nlevels}.")
            val = np.array([int(nd_nlevels)], dtype=np.int32)
            cudss.config_set(
                self._solver_config,
                cudss.ConfigParam.ND_NLEVELS,
                val.ctypes.data,
                val.nbytes,
            )

        if host_nthreads is not None:
            if int(host_nthreads) < 1:
                raise ValueError(f"host_nthreads must be >= 1, got {host_nthreads}.")
            val = np.array([int(host_nthreads)], dtype=np.int32)
            cudss.config_set(
                self._solver_config,
                cudss.ConfigParam.HOST_NTHREADS,
                val.ctypes.data,
                val.nbytes,
            )

        self._solver_data = cudss.data_create(self._solver_handle)

        self._matrix_handle = None
        self._indptr_ptr = None
        self._indices_ptr = None
        self._nrows_global = None
        # Keep Python references to the GPU buffers backing _matrix_handle
        # so CuPy's memory pool cannot reclaim them between phases.
        self._indptr = None
        self._indices = None
        self._data = None

        self._cudss_local_rows = None
        if local_rows is not None:
            start, stop = local_rows
            # NOTE: cuDSS uses inclusive end row.
            self._cudss_local_rows = (int(start), int(stop) - 1)

        if comm is not None:
            comm_lib = os.getenv("CUDSS_COMM_LIB")

            if comm_lib is None:
                raise ValueError(
                    "CUDSS_COMM_LIB environment variable is not set. "
                    "Please set it to the path to your "
                    "'libcudss_commlayer_<mpi|nccl>.so' shared library."
                )

            cudss.set_comm_layer(self._solver_handle, comm_lib)

            # Keep the communicator alive to avoid garbage collection of
            # the underlying MPI communicator.
            self._mpi_comm = comm._mpi_comm
            host_comm_address = MPI._addressof(comm._mpi_comm)
            host_comm_size = MPI._sizeof(MPI.Comm)
            cudss.data_set(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.COMM_HOST,
                host_comm_address,
                size_in_bytes=host_comm_size,
            )

            if "openmpi" in comm_lib.lower() or "mpich" in comm_lib.lower():
                device_comm_address = host_comm_address
                device_comm_size = host_comm_size

            elif "nccl" in comm_lib.lower():
                if not hasattr(comm, "_nccl_comm"):
                    raise ValueError(
                        "The provided communicator does not have an NCCL communicator. "
                        "Please set the backend to NCCL."
                    )
                self._nccl_comm = ctypes.c_void_p(comm._nccl_comm._comm.comm)
                device_comm_address = ctypes.addressof(self._nccl_comm)
                device_comm_size = ctypes.sizeof(self._nccl_comm)
            else:
                raise ValueError(
                    f"Unsupported communication library '{comm_lib}'. "
                    "Please use a library that contains 'openmpi', 'mpich', or 'nccl' in its name."
                )

            cudss.data_set(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.COMM_DEVICE,
                device_comm_address,
                size_in_bytes=device_comm_size,
            )

        resolved_threading_lib = _resolve_threading_lib(threading_lib)
        if resolved_threading_lib is not None:
            cudss.set_threading_layer(self._solver_handle, resolved_threading_lib)

    def _reset(self) -> None:
        """Destroys the cached cuDSS matrix descriptor and buffer refs."""
        if getattr(self, "_matrix_handle", None) is not None:
            cudss.matrix_destroy(self._matrix_handle)
            self._matrix_handle = None
        self._indptr_ptr = None
        self._indices_ptr = None
        self._nrows_global = None
        self._indptr = None
        self._indices = None
        self._data = None

    def close(self) -> None:
        """Frees all cuDSS solver handles and internal data structures."""
        self._reset()
        if hasattr(self, "_solver_data") and self._solver_data is not None:
            cudss.data_destroy(self._solver_handle, self._solver_data)
            self._solver_data = None
        if hasattr(self, "_solver_config") and self._solver_config is not None:
            cudss.config_destroy(self._solver_config)
            self._solver_config = None
        if hasattr(self, "_solver_handle") and self._solver_handle is not None:
            cudss.destroy(self._solver_handle)
            self._solver_handle = None
        self._state = SolverState.UNINITIALIZED

    def __del__(self) -> None:
        self.close()

    def _validate_csr(self, a: sparse.spmatrix) -> None:
        """Validates that ``a`` is a CuPy CSR matrix with int32 indices."""
        if get_array_module_name(a) != "cupyx":
            raise ValueError(
                "System matrix a must be a CuPy sparse CSR matrix on the GPU. "
                "Please transfer it to the GPU before calling this method."
            )
        if not sparse.isspmatrix_csr(a):
            raise ValueError(f"cuDSS requires a CSR matrix, got {type(a).__name__}.")
        if a.indices.dtype != cp.int32 or a.indptr.dtype != cp.int32:
            raise ValueError(
                "Matrix has unsupported index data type. "
                "Expected int32 for both indices and indptr, "
                f"but got {a.indices.dtype} and {a.indptr.dtype}."
            )

    def _create_cudss_csr(self, a: sparse.csr_matrix) -> int:
        """Creates a new cuDSS CSR descriptor for ``a``."""
        # NOTE: We assume that the matrix is always square and in the
        # case of a distributed matrix, partitioned along the rows.
        nrows = ncols = a.shape[1]

        csr_handle = cudss.matrix_create_csr(
            nrows=nrows,
            ncols=ncols,
            nnz=a.nnz,
            row_start=a.indptr.data.ptr,
            row_end=0,
            col_indices=a.indices.data.ptr,
            values=a.data.data.ptr,
            offset_type=nvmath.CudaDataType.CUDA_R_32I,
            index_type=nvmath.CudaDataType.CUDA_R_32I,
            value_type=self._value_type,
            mtype=self._mproperty,
            mview=self._mview,
            index_base=cudss.IndexBase.ZERO,
        )

        if self._cudss_local_rows is not None:
            cudss.matrix_set_distribution_row1d(csr_handle, *self._cudss_local_rows)

        return csr_handle

    def _create_cudss_array(self, arr: NDArray, nrows_global: int) -> int:
        """Creates a cuDSS wrapper for a column-major dense array."""
        array_handle = cudss.matrix_create_dn(
            nrows=nrows_global,
            ncols=arr.shape[1],
            ld=arr.shape[0],
            values=arr.data.ptr,
            value_type=self._value_type,
            layout=cudss.Layout.COL_MAJOR,
        )

        if self._cudss_local_rows is not None:
            cudss.matrix_set_distribution_row1d(array_handle, *self._cudss_local_rows)

        return array_handle

    def _execute_phase(
        self, phase: "cudss.Phase", matrix: int, solution: int, rhs: int
    ) -> None:
        """Executes a specific phase of the cuDSS solver."""
        synchronize_current_stream()
        cudss.execute(
            handle=self._solver_handle,
            phase=phase,
            solver_config=self._solver_config,
            solver_data=self._solver_data,
            input_matrix=matrix,
            solution=solution,
            rhs=rhs,
        )
        synchronize_current_stream()

    def _analyze(self, a: sparse.csr_matrix) -> None:
        """Performs symbolic factorization of the CSR matrix ``a``."""
        self._validate_csr(a)

        with profiler.profile_range(
            label="cuDSS: analysis", level="default", comm=self._comm
        ):
            self._reset()
            self._matrix_handle = self._create_cudss_csr(a)
            self._indptr_ptr = a.indptr.data.ptr
            self._indices_ptr = a.indices.data.ptr
            self._nrows_global = a.shape[1]
            self._indptr = a.indptr
            self._indices = a.indices
            self._data = a.data

            if self._user_perm is not None:
                if len(self._user_perm) != self._nrows_global:
                    raise ValueError(
                        f"user_perm length ({len(self._user_perm)}) does not match "
                        f"matrix dimension ({self._nrows_global})."
                    )
                cudss.data_set(
                    self._solver_handle,
                    self._solver_data,
                    cudss.DataParam.USER_PERM,
                    self._user_perm.ctypes.data,
                    self._user_perm.nbytes,
                )
            if self._user_nd_partition_tree is not None:
                cudss.data_set(
                    self._solver_handle,
                    self._solver_data,
                    cudss.DataParam.USER_ND_PARTITION_TREE,
                    self._user_nd_partition_tree.ctypes.data,
                    self._user_nd_partition_tree.nbytes,
                )

            self._execute_phase(cudss.Phase.ANALYSIS, self._matrix_handle, 0, 0)

            if QTX_PROFILE_LEVEL == "debug":
                mem_estimates = np.zeros(16, dtype=np.int64)
                size_written = np.zeros(1, dtype=np.uint64)
                cudss.data_get(
                    self._solver_handle,
                    self._solver_data,
                    cudss.DataParam.MEMORY_ESTIMATES,
                    mem_estimates.ctypes.data,
                    mem_estimates.nbytes,
                    size_written.ctypes.data,
                )
                message = (
                    f"\n[Memory, rank {quatrex_comm.rank}]: cudss memory estimates"
                )
                message += "\n" + "-" * 80
                message += f"\nPermanent Device Memory: {mem_estimates[0] / 1e9} GB"
                message += f"\nPeak Device Memory: {mem_estimates[1] / 1e9} GB"
                message += f"\nPermanent Host Memory: {mem_estimates[2] / 1e9} GB"
                message += f"\nPeak Host Memory: {mem_estimates[3] / 1e9} GB"
                message += "\n" + "-" * 80 + "\n"
                print(message, flush=True)

    def _factorize(self, a: sparse.csr_matrix) -> None:
        """Performs numerical factorization of the CSR matrix ``a``."""
        self._validate_csr(a)

        if a.indptr.data.ptr != self._indptr_ptr:
            raise ValueError(
                "Cannot reuse cuDSS analysis with a different matrix row pointer "
                "(indptr). Keep indptr/indices constant and update 'a.data' "
                "in-place, or call analyze(a) again."
            )
        if a.indices.data.ptr != self._indices_ptr:
            raise ValueError(
                "Cannot reuse cuDSS analysis with a different matrix column "
                "indices pointer (indices). Keep indptr/indices constant and "
                "update 'a.data' in-place, or call analyze(a) again."
            )

        with profiler.profile_range(
            label="cuDSS: factorization", level="default", comm=self._comm
        ):
            cudss.matrix_set_values(self._matrix_handle, a.data.data.ptr)
            self._data = a.data
            self._execute_phase(cudss.Phase.FACTORIZATION, self._matrix_handle, 0, 0)

    def _solve(self, b: NDArray) -> NDArray:
        """Solves the factorized linear system for ``b``."""
        if get_array_module_name(b) != "cupy":
            raise ValueError(
                "Right-hand side b must be a CuPy array on the GPU. "
                "Please transfer it to the GPU before calling this method."
            )

        with profiler.profile_range(
            label="cuDSS: solve", level="default", comm=self._comm
        ):
            b_shape = b.shape
            if b.ndim == 1:
                b = b.reshape(-1, 1)

            b = cp.asfortranarray(b)
            x = cp.zeros_like(b, order="F")

            solution_handle = rhs_handle = None
            try:
                solution_handle = self._create_cudss_array(
                    x, nrows_global=self._nrows_global
                )
                rhs_handle = self._create_cudss_array(
                    b, nrows_global=self._nrows_global
                )
                self._execute_phase(
                    cudss.Phase.SOLVE, self._matrix_handle, solution_handle, rhs_handle
                )
            finally:
                for handle in (solution_handle, rhs_handle):
                    if handle is not None:
                        cudss.matrix_destroy(handle)

            return x.reshape(b_shape)

    def get_factorization_info(self) -> dict[str, Any]:
        """Returns factorization metadata, LU fill-in, and cuDSS memory estimates."""
        info = super().get_factorization_info()
        if (
            not self.is_analyzed
            or self._solver_handle is None
            or self._solver_data is None
        ):
            return info

        size_written = np.zeros(1, dtype=np.uint64)

        try:
            lu_nnz_arr = np.zeros(1, dtype=np.int64)
            cudss.data_get(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.LU_NNZ,
                lu_nnz_arr.ctypes.data,
                lu_nnz_arr.nbytes,
                size_written.ctypes.data,
            )
            lu_nnz = int(lu_nnz_arr[0])
            if lu_nnz >= 0:
                info["lu_nnz"] = lu_nnz
                info["lu_values_bytes"] = lu_nnz * int(self.matrix_dtype.itemsize)
        except Exception:
            pass

        try:
            flops_arr = np.zeros(1, dtype=np.int64)
            cudss.data_get(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.FLOPS,
                flops_arr.ctypes.data,
                flops_arr.nbytes,
                size_written.ctypes.data,
            )
            raw_flops = int(flops_arr[0])
            if raw_flops >= 0:
                # cuDSS CUDSS_DATA_FLOPS counts scalar/element ops (1 complex
                # FMA = 2 element ops instead of 8 real FLOPs), so scale by 4
                # for complex dtypes to report standard real FLOPs.
                arith_scale = (
                    4 if xp.issubdtype(self.matrix_dtype, xp.complexfloating) else 1
                )
                info["factor_flops"] = raw_flops * arith_scale
                info["factor_flops_is_global"] = self._comm is not None
        except Exception:
            pass

        try:
            mem_estimates = np.zeros(16, dtype=np.int64)
            cudss.data_get(
                self._solver_handle,
                self._solver_data,
                cudss.DataParam.MEMORY_ESTIMATES,
                mem_estimates.ctypes.data,
                mem_estimates.nbytes,
                size_written.ctypes.data,
            )
            info["cudss_perm_dev_bytes"] = max(0, int(mem_estimates[0]))
            info["cudss_peak_dev_bytes"] = max(0, int(mem_estimates[1]))
            info["cudss_perm_host_bytes"] = max(0, int(mem_estimates[2]))
            info["cudss_peak_host_bytes"] = max(0, int(mem_estimates[3]))
        except Exception:
            pass

        return info
