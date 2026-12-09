# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Serial and MPI unit tests for ``qtmg.redistribution.DomainRedistributor``."""

import numpy as np
import pytest

from qtmg.basis.eigen_problem import HamiltonianOverlapProblem
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.redistribution import DomainRedistributor
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.gpu_utils import get_host
from qttools.utils.mpi_utils import get_section_sizes
from qttools.wave_function_solver import SuperLU


def _configure_block_comm(block_comm_size: int) -> None:
    comm.configure(block_comm_size=block_comm_size, override=True)


def _row_offsets(n: int, size: int) -> np.ndarray:
    section_sizes, _ = get_section_sizes(n, size)
    return np.cumsum([0] + section_sizes, dtype=np.int64)


def _grid_problem(
    nx: int,
    ny: int = 2,
    partitions: tuple[int, int, int] = (4, 1, 1),
    periodic: bool = False,
    hops: int = 1,
    dtype=xp.complex128,
    seed: int = 0,
):
    """Builds a 2D-grid sparse non-symmetric diagonally dominant test matrix and partition."""
    n = nx * ny
    rng = np.random.default_rng(seed)

    coords = np.zeros((n, 3), dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            idx = ix * ny + iy
            coords[idx, 0] = float(ix)
            coords[idx, 1] = float(iy)
    lattice = np.diag([float(nx), float(ny), 1.0])

    # Build sparse matrix with nearest-neighbor couplings + diagonal dominance.
    rows = []
    cols = []
    vals = []
    is_complex = xp.issubdtype(xp.dtype(dtype), xp.complexfloating)

    def _rand_val():
        if is_complex:
            return complex(rng.standard_normal(), rng.standard_normal())
        return float(rng.standard_normal())

    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            rows.append(u)
            cols.append(u)
            vals.append(5.0 + (0.5j if is_complex else 0.0) + 0.1 * _rand_val())
            neighbors = []
            if ix + 1 < nx:
                neighbors.append((ix + 1) * ny + iy)
            elif periodic and nx > 2:
                neighbors.append(0 * ny + iy)
            if ix - 1 >= 0:
                neighbors.append((ix - 1) * ny + iy)
            elif periodic and nx > 2:
                neighbors.append((nx - 1) * ny + iy)
            if iy + 1 < ny:
                neighbors.append(ix * ny + (iy + 1))
            if iy - 1 >= 0:
                neighbors.append(ix * ny + (iy - 1))
            for v in neighbors:
                rows.append(u)
                cols.append(v)
                vals.append(0.2 * _rand_val())

    a_full = sparse.csr_matrix(
        (
            xp.asarray(vals, dtype=dtype),
            (xp.asarray(rows, dtype=xp.int64), xp.asarray(cols, dtype=xp.int64)),
        ),
        shape=(n, n),
    )

    coords_xp = xp.asarray(coords)
    partition = partition_orbitals(
        coords_xp, lattice, partitions, periodic=(periodic, False, False)
    )
    overlapping = add_overlap(
        partition,
        coords_xp,
        lattice,
        overlap_hops=hops,
        graph=a_full,
    )
    return a_full, overlapping


def _distribute_matrix(a_full: sparse.csr_matrix, kind: str, offsets: np.ndarray):
    start = int(offsets[comm.block.rank])
    end = int(offsets[comm.block.rank + 1])
    local_sp = a_full[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    raise ValueError(f"Unknown kind: {kind}")


# ---------------------------------------------------------------------------
# Serial tests (run without MPI)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("filter_cols", [True, False])
def test_serial_redistribution(dtype, filter_cols):
    a_full, overlapping = _grid_problem(
        nx=10, ny=2, partitions=(3, 1, 1), hops=1, dtype=dtype
    )
    redist = DomainRedistributor(overlapping, comm=None)

    assert redist.n_orbitals == a_full.shape[0]
    assert redist.n_local_rows == a_full.shape[0]
    assert redist.local_domain_ids == (0, 1, 2)
    assert redist.n_local_union == a_full.shape[0]

    a_loc = redist.redistribute_matrix(a_full, filter_cols=filter_cols)
    assert a_loc.shape == a_full.shape
    xp.testing.assert_allclose(a_loc.toarray(), a_full.toarray(), atol=1e-13)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((a_full.shape[0], 3))
    if xp.issubdtype(xp.dtype(dtype), xp.complexfloating):
        x_np = x_np + 1j * rng.standard_normal((a_full.shape[0], 3))
    x = xp.asarray(x_np, dtype=dtype)

    x_loc = redist.gather_to_local(x)
    xp.testing.assert_allclose(x_loc, x, atol=1e-13)

    y_sum = redist.scatter_from_local(x_loc, mode="sum")
    y_core = redist.scatter_from_local(x_loc, mode="core")
    xp.testing.assert_allclose(y_sum, x, atol=1e-13)
    xp.testing.assert_allclose(y_core, x, atol=1e-13)


def test_serial_validation_errors():
    a_full, overlapping = _grid_problem(nx=6, ny=2, partitions=(2, 1, 1), hops=1)
    redist = DomainRedistributor(overlapping, comm=None)

    with pytest.raises(ValueError, match="n_local_rows"):
        DomainRedistributor(overlapping, comm=None, n_local_rows=5)
    with pytest.raises(ValueError, match="domain_owner"):
        DomainRedistributor(overlapping, comm=None, domain_owner=np.array([0, 1]))
    with pytest.raises(ValueError, match="mode"):
        redist.scatter_from_local(xp.zeros(redist.n_local_union), mode="invalid")
    with pytest.raises(ValueError, match="Expected vector"):
        redist.gather_to_local(xp.zeros(redist.n_local_rows + 1))
    with pytest.raises(TypeError, match="sparse matrix or DCSX"):
        redist.redistribute_matrix(xp.zeros((12, 12)))


# ---------------------------------------------------------------------------
# Distributed MPI tests
# ---------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize(
    "nx,partitions", [(12, (4, 1, 1)), (13, (6, 1, 1)), (10, (2, 1, 1))]
)
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("hops", [0, 1, 2])
@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("mat_kind", ["csr", "dcsx"])
@pytest.mark.parametrize("filter_cols", [True, False])
def test_distributed_redistribute_matrix(
    nx, partitions, periodic, hops, dtype, mat_kind, filter_cols
):
    _configure_block_comm(comm.size)
    a_full, overlapping = _grid_problem(
        nx=nx, ny=2, partitions=partitions, periodic=periodic, hops=hops, dtype=dtype
    )
    offsets = _row_offsets(a_full.shape[0], comm.block.size)
    a_dist = _distribute_matrix(a_full, mat_kind, offsets)

    redist = DomainRedistributor(
        overlapping,
        comm=comm.block,
        row_offsets=a_dist.row_offsets if isinstance(a_dist, DCSX) else offsets,
    )
    a_loc = redist.redistribute_matrix(a_dist, filter_cols=filter_cols)

    u = redist.local_global_indices
    if filter_cols:
        expected = (
            a_full[u, :][:, u] if u.size > 0 else sparse.csr_matrix((0, 0), dtype=dtype)
        )
    else:
        expected = (
            a_full[u, :]
            if u.size > 0
            else sparse.csr_matrix((0, a_full.shape[1]), dtype=dtype)
        )

    assert a_loc.shape == expected.shape
    assert a_loc.dtype == xp.dtype(dtype)
    xp.testing.assert_allclose(a_loc.toarray(), expected.toarray(), atol=1e-13)

    # Verify local_overlapping invariants match global overlapping.
    global_reach = max(
        (float(d.max()) for d in overlapping.distances if d.size), default=0.0
    )
    assert redist.global_reach == pytest.approx(global_reach)
    assert redist.local_overlapping.n_domains == len(redist.local_domain_ids)
    for k_loc, k_glob in enumerate(redist.local_domain_ids):
        assert redist.local_overlapping.n_core(k_loc) == overlapping.n_core(k_glob)
        idx_loc = redist.local_overlapping.indices[k_loc]
        xp.testing.assert_array_equal(u[idx_loc], overlapping.indices[k_glob])
        xp.testing.assert_allclose(
            redist.local_overlapping.distances[k_loc], overlapping.distances[k_glob]
        )
        xp.testing.assert_allclose(
            redist.local_overlapping.weights[k_loc], overlapping.weights[k_glob]
        )


@pytest.mark.mpi
@pytest.mark.parametrize("n_rhs", [None, 1, 3])
@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("custom_owner", [False, True])
def test_distributed_vector_gather_scatter_and_adjoint(n_rhs, dtype, custom_owner):
    _configure_block_comm(comm.size)
    # 2D transverse partition creates non-trivial cross-rank overlap & core exchanges.
    a_full, overlapping = _grid_problem(
        nx=11, ny=3, partitions=(3, 2, 1), periodic=False, hops=1, dtype=dtype
    )
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    if custom_owner:
        # Round-robin / asymmetric ownership (also tests non-contiguous & idle-rank-like patterns).
        owner = np.array(
            [(k * 2 + 1) % comm.block.size for k in range(overlapping.n_domains)],
            dtype=np.int64,
        )
    else:
        owner = None

    redist = DomainRedistributor(
        overlapping,
        comm=comm.block,
        n_local_rows=end - start,
        domain_owner=owner,
    )

    rng = np.random.default_rng(123)
    shape = (n,) if n_rhs is None else (n, n_rhs)
    x_np = rng.standard_normal(shape)
    if xp.issubdtype(xp.dtype(dtype), xp.complexfloating):
        x_np = x_np + 1j * rng.standard_normal(shape)
    x_full = xp.asarray(x_np, dtype=dtype)
    x_row = x_full[start:end]

    # 1. gather_to_local matches x_full[U_r].
    x_loc = redist.gather_to_local(x_row)
    expected_loc = x_full[redist.local_global_indices]
    xp.testing.assert_allclose(x_loc, expected_loc, atol=1e-13)

    # 2. scatter_from_local(mode="core") reproduces x_row identically.
    y_core = redist.scatter_from_local(x_loc, mode="core")
    xp.testing.assert_allclose(y_core, x_row, atol=1e-13)

    # 3. Partition-of-unity weighted sum reproduces x_row identically.
    y_pou_loc = xp.zeros_like(x_loc)
    for k_loc, idx_loc in enumerate(redist.local_overlapping.indices):
        w = redist.local_overlapping.weights[k_loc]
        if n_rhs is None:
            y_pou_loc[idx_loc] += w * x_loc[idx_loc]
        else:
            y_pou_loc[idx_loc] += w[:, None] * x_loc[idx_loc]
    y_pou_row = redist.scatter_from_local(y_pou_loc, mode="sum")
    xp.testing.assert_allclose(y_pou_row, x_row, atol=1e-13)

    # 4. Exact adjointness: <gather(x), y_loc> == <x, scatter_sum(y_loc)>.
    rng_rank = np.random.default_rng(1000 + comm.block.rank)
    y_shape = (
        (redist.n_local_union,) if n_rhs is None else (redist.n_local_union, n_rhs)
    )
    y_np = rng_rank.standard_normal(y_shape)
    if xp.issubdtype(xp.dtype(dtype), xp.complexfloating):
        y_np = y_np + 1j * rng_rank.standard_normal(y_shape)
    y_loc_rand = xp.asarray(y_np, dtype=dtype)

    s_row = redist.scatter_from_local(y_loc_rand, mode="sum")

    lhs_local = np.array(
        [complex(get_host(xp.vdot(x_loc, y_loc_rand)))], dtype=np.complex128
    )
    rhs_local = np.array(
        [complex(get_host(xp.vdot(x_row, s_row)))], dtype=np.complex128
    )
    lhs_global = np.zeros_like(lhs_local)
    rhs_global = np.zeros_like(rhs_local)
    comm.block.all_reduce(lhs_local, lhs_global, op="sum", backend="device_mpi")
    comm.block.all_reduce(rhs_local, rhs_global, op="sum", backend="device_mpi")
    np.testing.assert_allclose(lhs_global, rhs_global, rtol=1e-12, atol=1e-12)


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["ras", "weighted"])
@pytest.mark.parametrize("cap_strength", [0.0, 0.25])
def test_distributed_schwarz_and_eigenproblem_smoke(mode, cap_strength):
    """End-to-end check: unmodified SchwarzPreconditioner & HamiltonianOverlapProblem
    with DomainRedistributor reproduce exact serial results."""
    _configure_block_comm(comm.size)
    a_full, overlapping = _grid_problem(
        nx=12, ny=2, partitions=(4, 1, 1), periodic=False, hops=1, dtype=xp.complex128
    )
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    # Serial reference Schwarz.
    ref_schwarz = SchwarzPreconditioner(
        overlapping, SuperLU, cap_strength=cap_strength, mode=mode, dtype=xp.complex128
    )
    ref_schwarz.preprocess(a_full)

    rng = np.random.default_rng(42)
    x_full = xp.asarray(
        rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)),
        dtype=xp.complex128,
    )
    y_ref = ref_schwarz @ x_full

    # Distributed Schwarz via DomainRedistributor.
    a_dcsx = DCSX.from_sparray(a_full[start:end, :], symmetry=None, allocate=True)
    redist = DomainRedistributor(
        overlapping, comm=comm.block, row_offsets=a_dcsx.row_offsets
    )
    a_loc = redist.redistribute_matrix(a_dcsx)

    loc_schwarz = SchwarzPreconditioner(
        redist.local_overlapping,
        SuperLU,
        cap_strength=cap_strength,
        mode=mode,
        dtype=xp.complex128,
    )
    # Match global reach if local domains happen to have smaller max distance.
    if redist.global_reach > 0:
        loc_schwarz._cap_ramps = [
            (d / redist.global_reach) ** 2 for d in redist.local_overlapping.distances
        ]
    loc_schwarz.preprocess(a_loc)

    x_loc = redist.gather_to_local(x_full[start:end])
    y_loc = loc_schwarz @ x_loc
    scatter_mode = "core" if mode == "ras" else "sum"
    y_dist = redist.scatter_from_local(y_loc, mode=scatter_mode)

    xp.testing.assert_allclose(y_dist, y_ref[start:end], rtol=1e-11, atol=1e-11)

    # Smoke check HamiltonianOverlapProblem on local redistributed matrix.
    ref_prob = HamiltonianOverlapProblem(a_full, cap_strength=0.0)
    loc_prob = HamiltonianOverlapProblem(a_loc, cap_strength=0.0)
    for k_loc, k_glob in enumerate(redist.local_domain_ids):
        h_ref, _ = ref_prob.build(k_glob, overlapping)
        h_loc, _ = loc_prob.build(k_loc, redist.local_overlapping)
        xp.testing.assert_allclose(h_loc.toarray(), h_ref.toarray(), atol=1e-13)

    ref_schwarz.close()
    loc_schwarz.close()


@pytest.mark.mpi
def test_distributed_subcommunicator():
    if comm.size < 4:
        pytest.skip("Requires at least 4 MPI ranks to test block_comm_size=2.")

    _configure_block_comm(2)
    a_full, overlapping = _grid_problem(
        nx=10, ny=2, partitions=(4, 1, 1), hops=1, dtype=xp.complex128
    )
    offsets = _row_offsets(a_full.shape[0], comm.block.size)
    a_dcsx = _distribute_matrix(a_full, "dcsx", offsets)

    redist = DomainRedistributor(
        overlapping, comm=comm.block, row_offsets=a_dcsx.row_offsets
    )
    a_loc = redist.redistribute_matrix(a_dcsx)
    u = redist.local_global_indices
    xp.testing.assert_allclose(
        a_loc.toarray(), a_full[u, :][:, u].toarray(), atol=1e-13
    )


@pytest.mark.mpi
def test_distributed_error_handling():
    _configure_block_comm(comm.size)
    a_full, overlapping = _grid_problem(
        nx=8, ny=2, partitions=(2, 1, 1), hops=1, dtype=xp.float64
    )
    offsets = _row_offsets(a_full.shape[0], comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    redist = DomainRedistributor(overlapping, comm=comm.block, row_offsets=offsets)

    # Reject symmetric DCSX.
    a_sym = DCSX.from_sparray(a_full[start:end, :], symmetry="symmetric", allocate=True)
    with pytest.raises(ValueError, match="non-symmetric"):
        redist.redistribute_matrix(a_sym)

    # Reject unallocated DCSX.
    a_unalloc = DCSX.from_sparray(a_full[start:end, :], symmetry=None, allocate=False)
    with pytest.raises(ValueError, match="allocated"):
        redist.redistribute_matrix(a_unalloc)

    # Reject wrong shape.
    with pytest.raises(ValueError, match="Expected local matrix"):
        redist.redistribute_matrix(a_full)


@pytest.mark.mpi
@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("custom_owner", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_distributed_scatter_sparse_to_row_block(dtype, custom_owner, periodic):
    """scatter_sparse_to_row_block reproduces global CSC row-block slices exactly."""
    _configure_block_comm(comm.size)
    a_full, overlapping = _grid_problem(
        nx=11, ny=2, partitions=(5, 1, 1), periodic=periodic, hops=1, dtype=dtype
    )
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    if custom_owner:
        owner = np.array(
            [(k * 2 + 1) % comm.block.size for k in range(overlapping.n_domains)],
            dtype=np.int64,
        )
    else:
        owner = None

    redist = DomainRedistributor(
        overlapping,
        comm=comm.block,
        row_offsets=offsets,
        domain_owner=owner,
    )

    # Build a deterministic global sparse matrix P with 2 columns per domain.
    rng = np.random.default_rng(77)
    is_complex = xp.issubdtype(xp.dtype(dtype), xp.complexfloating)
    cols_per_dom = 2
    n_global_cols = overlapping.n_domains * cols_per_dom
    p_global_dense = np.zeros(
        (n, n_global_cols), dtype=np.complex128 if is_complex else np.float64
    )
    dom_blocks = []
    for k in range(overlapping.n_domains):
        idx_g = np.asarray(get_host(overlapping.indices[k]), dtype=np.int64)
        blk = rng.standard_normal((idx_g.size, cols_per_dom))
        if is_complex:
            blk = blk + 1j * rng.standard_normal((idx_g.size, cols_per_dom))
        p_global_dense[idx_g, k * cols_per_dom : (k + 1) * cols_per_dom] = blk
        dom_blocks.append(blk)

    # Assemble local union CSC matrix for this rank's owned domains.
    row_parts = []
    col_parts = []
    val_parts = []
    col_global_parts = []
    local_col_cursor = 0
    for k_loc, k_glob in enumerate(redist.local_domain_ids):
        idx_l = redist.local_overlapping.indices[k_loc]
        blk = xp.asarray(dom_blocks[k_glob], dtype=dtype)
        row_parts.append(xp.tile(idx_l.astype(xp.int64), cols_per_dom))
        col_parts.append(
            xp.repeat(
                xp.arange(
                    local_col_cursor, local_col_cursor + cols_per_dom, dtype=xp.int64
                ),
                idx_l.size,
            )
        )
        val_parts.append(blk.T.ravel())
        col_global_parts.append(
            xp.arange(
                k_glob * cols_per_dom,
                (k_glob + 1) * cols_per_dom,
                dtype=xp.int64,
            )
        )
        local_col_cursor += cols_per_dom

    if local_col_cursor == 0:
        local_mat = sparse.csc_matrix((redist.n_local_union, 0), dtype=dtype)
        col_global = xp.empty(0, dtype=xp.int64)
    else:
        local_mat = sparse.csc_matrix(
            (
                xp.concatenate(val_parts),
                (xp.concatenate(row_parts), xp.concatenate(col_parts)),
            ),
            shape=(redist.n_local_union, local_col_cursor),
            dtype=dtype,
        )
        col_global = xp.concatenate(col_global_parts)

    p_row = redist.scatter_sparse_to_row_block(local_mat, col_global, n_global_cols)
    assert sparse.isspmatrix_csc(p_row)
    assert p_row.shape == (end - start, n_global_cols)
    assert p_row.dtype == xp.dtype(dtype)
    xp.testing.assert_allclose(
        p_row.toarray(),
        xp.asarray(p_global_dense[start:end, :], dtype=dtype),
        atol=1e-13,
    )

    # Zero global columns case.
    p_empty = redist.scatter_sparse_to_row_block(
        sparse.csc_matrix((redist.n_local_union, 0), dtype=dtype),
        xp.empty(0, dtype=xp.int64),
        0,
    )
    assert p_empty.shape == (end - start, 0)
