# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import numpy as np
import pytest
from mpi4py.MPI import COMM_WORLD as global_comm

from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures.csx import symmetry_ops
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes


@pytest.fixture(autouse=True, scope="module", params=[6, 3, 1])
def configure_comm(request):
    """Setup any state specific to the execution of the given module."""
    block_comm_size = request.param

    if global_comm.size < block_comm_size:
        pytest.skip(
            f"Skipping test for block comm size {block_comm_size} with global comm size {global_comm.size}."
        )

    # Configure the comm singleton with the parameterized block_comm_size
    comm.configure(
        block_comm_size=block_comm_size,
        override=True,
    )


def _create_coo(
    size: int,
    symmetry: str | None = None,
) -> sparse.coo_matrix:
    """Returns a random complex sparse array."""

    rng = xp.random.default_rng(seed=42)
    density = rng.uniform(low=0.1, high=0.3)
    coo = sparse.random(size, size, density=density, format="coo").astype(xp.complex128)
    coo.setdiag(rng.uniform(size=size) + 1j * rng.uniform(size=size))
    coo.data += 1j * rng.uniform(size=coo.nnz)

    # make the sparsity pattern symmetric
    coo_ = coo.copy()
    coo_.data[:] = rng.uniform(size=coo_.nnz) + 1j * rng.uniform(size=coo_.nnz)
    coo = coo + coo_.T
    coo = coo.tocoo()

    if symmetry is not None:
        coo_t = coo.copy()
        coo_t.data[:] = symmetry_ops[symmetry](coo_t.data)
        coo = coo + coo_t.T
        # Keep only the upper triangular part
        coo = sparse.triu(coo, format="coo")
        return coo

    return coo


def _create_coo_dcsx(
    size: int,
    local_stack_shape: tuple,
    symmetry: str | None = None,
    from_indices: bool = False,
) -> tuple[sparse.coo_matrix, sparse.coo_matrix, DCSX]:
    """Returns a random complex sparse array
    and a DCSX matrix with the same sparsity pattern.
    """
    coo = _create_coo(size, symmetry=symmetry) if global_comm.rank == 0 else None
    coo = global_comm.bcast(coo, root=0)

    section_sizes, __ = get_section_sizes(size, comm.block.size)
    row_offsets = np.cumsum([0] + section_sizes)

    local_sparray = coo.tocsr()[
        row_offsets[comm.block.rank] : row_offsets[comm.block.rank + 1], :
    ]

    if from_indices:
        local_sparray = local_sparray.tocoo()
        dcsx = DCSX.from_indices(
            row_ind=local_sparray.row,
            col_ind=local_sparray.col,
            shape=local_sparray.shape,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
            dtype=local_sparray.dtype,
        )
    else:
        dcsx = DCSX.from_sparray(
            sparray=local_sparray,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )
    dcsx.data = local_sparray.data

    return local_sparray, coo, dcsx


class TestCreation:
    """Tests the creation methods of DCSX."""

    @pytest.mark.parametrize("from_indices", [True, False])
    def test_from_sparray(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
        from_indices: bool,
    ):
        """Tests the creation of DCSX matrices from sparse arrays."""

        __, coo, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
            from_indices=from_indices,
        )
        dense_dcsx = dcsx._to_dense()
        if symmetry is not None:
            reference = coo.toarray() + xp.triu(
                symmetry_ops[symmetry](coo.toarray()), k=1
            ).swapaxes(-1, -2)
        else:
            reference = coo.toarray()

        assert xp.array_equiv(reference, dense_dcsx)


@pytest.mark.mpi(min_size=2)
class TestCreationDist(TestCreation):
    """Tests all tests of TestCreation in distributed setting."""

    pass


class TestConversion:
    """Tests for the conversion methods of DCSX."""

    def test_to_dense(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can convert a DCSX matrix to dense."""
        __, coo, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )
        if symmetry is not None:
            reference = coo.toarray() + xp.triu(
                symmetry_ops[symmetry](coo.toarray()), k=1
            ).swapaxes(-1, -2)
        else:
            reference = coo.toarray()

        reference = xp.broadcast_to(reference, local_stack_shape + (size, size))

        assert xp.allclose(reference, dcsx._to_dense())

    def test_graph_analysis(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can perform graph analysis on a DCSX matrix."""

        if symmetry is None:
            pytest.skip("Graph analysis is only relevant for symmetric matrices.")

        __, __, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )
        # Just check that it runs without errors or deadlocks.
        dcsx._graph_analysis()

    def test_expand_sparsity(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can expand the sparsity of a DCSX matrix."""

        if symmetry is None:
            pytest.skip("Expand sparsity is only relevant for symmetric matrices.")

        local_coo, coo, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )
        # Just check that it runs without errors or deadlocks.
        row_ind, col_ind = dcsx.expand_sparsity()

        test = sparse.coo_matrix(
            (xp.ones_like(row_ind, dtype=coo.dtype), (row_ind, col_ind)),
            shape=local_coo.shape,
        ).toarray()

        coo.data[:] = 1.0
        reference = coo + coo.T
        reference.data[:] = 1.0
        reference = reference.toarray()

        reference = reference[
            dcsx.row_offsets[comm.block.rank] : dcsx.row_offsets[comm.block.rank + 1], :
        ]

        assert xp.allclose(test, reference)

    def test_expand_symmetry(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can expand the symmetry of a DCSX matrix."""

        if symmetry is None or symmetry == "upper-triangular":
            pytest.skip("Expand symmetry is only relevant for symmetric matrices.")

        __, coo, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )
        # Just check that it runs without errors or deadlocks.
        full_dcsx = dcsx.expand_symmetry()

        test = full_dcsx._to_dense()
        reference = coo.toarray() + xp.triu(
            symmetry_ops[symmetry](coo.toarray()), k=1
        ).swapaxes(-1, -2)
        reference = xp.broadcast_to(reference, local_stack_shape + (size, size))

        assert xp.allclose(test, reference)

    def test_expand_symmetry_reusable_template(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests zero-sort chunked symmetry expansion into a reusable DCSX template."""
        if symmetry is None or symmetry == "upper-triangular":
            pytest.skip("Expand symmetry is only relevant for symmetric matrices.")

        __, coo, dcsx = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )

        template = dcsx.create_expanded_template()
        assert template._data is None
        assert template.symmetry is None
        assert dcsx._expand_plan is not None
        assert isinstance(dcsx._expand_plan.dst_self, np.ndarray)
        assert isinstance(dcsx._expand_plan.dst_local, np.ndarray)
        assert isinstance(dcsx._expand_plan.local_indices, np.ndarray)

        # Force multi-chunk scatter with a small chunk_size.
        out = dcsx.expand_symmetry(out=template, chunk_size=7)
        assert out is template

        reference = coo.toarray() + xp.triu(
            symmetry_ops[symmetry](coo.toarray()), k=1
        ).swapaxes(-1, -2)
        reference = xp.broadcast_to(reference, local_stack_shape + (size, size))
        assert xp.allclose(out._to_dense(), reference)

        # Reuse template after free_data() and updated numerical values.
        template.free_data()
        assert template._data is None
        dcsx.data *= 2.5
        out2 = dcsx.expand_symmetry(out=template, chunk_size=7)
        assert out2 is template
        assert xp.allclose(out2._to_dense(), 2.5 * reference)


@pytest.mark.mpi(min_size=2)
class TestConversionDist(TestConversion):
    """Tests all tests of TestConversion in distributed setting."""

    pass


class TestInplace:
    """Tests for the inplace methods of DCSX."""

    def test_add_(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can add a DCSX matrix to another DCSX matrix."""
        __, coo, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )

        # randomly mask the `coo` matrix to create a new sparse matrix with a subset of the sparsity pattern of `coo`
        rng = xp.random.default_rng(seed=42)
        # choose a random subset of the non-zero entries of `coo` to keep
        mask = rng.random(coo.nnz) > 0.5
        coo = sparse.coo_matrix(
            (coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape
        )

        local_sparray = coo.tocsr()[
            a.row_offsets[comm.block.rank] : a.row_offsets[comm.block.rank + 1], :
        ]

        b = DCSX.from_sparray(
            sparray=local_sparray,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )

        a_dense = a._to_dense()
        b_dense = b._to_dense()

        a.add_(b)

        assert xp.allclose(a._to_dense(), a_dense + b_dense)

    def test_multiply_colwise(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can multiply a DCSX matrix by a column-wise vector."""
        local_coo, __, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )

        rng = xp.random.default_rng(seed=42)
        colwise = rng.uniform(size=a.num_cols) + 1j * rng.uniform(size=a.num_cols)

        a.multiply_(colwise)
        coo = local_coo.multiply(colwise).toarray()
        reference = xp.broadcast_to(coo, local_stack_shape + (a.num_rows, a.num_cols))

        assert xp.allclose(a.toarray(), reference)

    def test_multiply_rowwise(
        self,
        size: int,
        local_stack_shape: tuple,
        symmetry: str | None,
    ):
        """Tests that we can multiply a DCSX matrix by a row-wise vector."""
        local_coo, __, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
        )

        rng = xp.random.default_rng(seed=42)
        rowwise = rng.uniform(size=a.num_rows) + 1j * rng.uniform(size=a.num_rows)
        rowwise = rowwise[:, None]

        a.multiply_(rowwise)
        coo = local_coo.multiply(rowwise).toarray()
        reference = xp.broadcast_to(coo, local_stack_shape + (a.num_rows, a.num_cols))

        assert xp.allclose(a.toarray(), reference)


@pytest.mark.mpi(min_size=2)
class TestInplaceDist(TestInplace):
    """Tests all tests of TestInplace in distributed setting."""

    pass


class TestAccess:
    """Tests for the access methods of DCSX."""

    def test_get_tile(
        self,
        size: int,
        local_stack_shape: tuple,
    ):
        """Tests that we can get a tile from a DCSX matrix."""
        local_coo, __, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
        )

        rng = xp.random.default_rng(seed=42)

        rows = xp.arange(a.num_rows)
        cols = xp.arange(a.num_cols)

        mask = rng.random(a.num_rows) > 0.5
        rows = rows[mask]

        mask = rng.random(a.num_cols) > 0.5
        cols = cols[mask]

        test_tile = a.get_tile(rows, cols).toarray()

        ref_tile = local_coo.tocsr()[rows, :][:, cols].toarray()
        ref_tile = xp.broadcast_to(ref_tile, local_stack_shape + ref_tile.shape)

        assert xp.allclose(test_tile, ref_tile)

    def test_get_tile_empty(
        self,
        size: int,
        local_stack_shape: tuple,
    ):
        """Tests that we can get an empty tile from a DCSX matrix."""

        __, __, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
        )

        rows = xp.array([], dtype=xp.int64)

        test_tile = a.get_tile(rows).toarray()

        assert test_tile.shape[-2] == 0
        assert test_tile.shape[-1] == a.num_cols


@pytest.mark.mpi(min_size=2)
class TestAccessDist(TestAccess):
    """Tests all tests of TestAccess in distributed setting."""

    pass


class TestOperations:
    """Tests for the operation on DCSX matrices."""

    @pytest.mark.parametrize("rhs_size", [(10,), tuple()])
    def test_matmul(
        self,
        size: int,
        local_stack_shape: tuple,
        rhs_size: tuple,
    ):
        """Tests distributed SpMM on a structurally symmetric DCSX matrix."""
        __, coo, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
        )

        rng = xp.random.default_rng(seed=42)
        rhs = rng.uniform(size=(size,) + rhs_size) + 1j * rng.uniform(
            size=(size,) + rhs_size
        )
        start = int(a.row_offsets[comm.block.rank])
        end = int(a.row_offsets[comm.block.rank + 1])
        rhs_local = rhs[start:end]

        out = a @ rhs_local

        dense = coo.toarray()
        ref = dense[start:end, :] @ rhs
        ref = xp.broadcast_to(ref, local_stack_shape + ref.shape)

        assert xp.allclose(out, ref)

    @pytest.mark.parametrize("rhs_size", [(6,), tuple()])
    def test_matmul_real_matrix_complex_rhs(
        self,
        size: int,
        local_stack_shape: tuple,
        rhs_size: tuple,
    ):
        """Tests distributed SpMM with a real float64 DCSX and complex128 RHS."""
        __, coo_c, _ = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
        )
        coo = sparse.coo_matrix(
            (coo_c.data.real.astype(xp.float64), (coo_c.row, coo_c.col)),
            shape=coo_c.shape,
        )
        section_sizes, __ = get_section_sizes(size, comm.block.size)
        row_offsets = np.cumsum([0] + section_sizes)
        start = int(row_offsets[comm.block.rank])
        end = int(row_offsets[comm.block.rank + 1])
        local_sparray = coo.tocsr()[start:end, :]
        a = DCSX.from_sparray(
            sparray=local_sparray,
            local_stack_shape=local_stack_shape,
            symmetry=None,
        )
        a.data = local_sparray.data

        rng = xp.random.default_rng(seed=73)
        rhs = rng.uniform(size=(size,) + rhs_size) + 1j * rng.uniform(
            size=(size,) + rhs_size
        )
        out = a @ rhs[start:end]

        ref = coo.toarray()[start:end, :] @ rhs
        ref = xp.broadcast_to(ref, local_stack_shape + ref.shape)

        assert out.dtype == xp.complex128
        assert xp.allclose(out, ref)

    def test_matmul_reuses_plan_after_data_update(
        self,
        size: int,
        local_stack_shape: tuple,
    ):
        """Tests that mutating DCSX.data reuses the cached SpMM plan."""
        __, coo, a = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
        )
        start = int(a.row_offsets[comm.block.rank])
        end = int(a.row_offsets[comm.block.rank + 1])

        rng = xp.random.default_rng(seed=99)
        rhs = rng.uniform(size=(size, 4)) + 1j * rng.uniform(size=(size, 4))
        rhs_local = rhs[start:end]

        out1 = a @ rhs_local
        plan1 = a._spmm_plan
        if comm.block.size > 1:
            assert plan1 is not None

        a.data = a.data * 2.5
        out2 = a @ rhs_local
        assert a._spmm_plan is plan1
        assert xp.allclose(out2, 2.5 * out1)

        ref = coo.toarray()[start:end, :] @ rhs
        ref = xp.broadcast_to(ref, local_stack_shape + ref.shape)
        assert xp.allclose(out1, ref)

    def test_matmul_zero_columns_and_diagonal_only(
        self,
        size: int,
        local_stack_shape: tuple,
    ):
        """Tests 0-column 2D RHS and diagonal-only DCSX (no halo peers)."""
        section_sizes, __ = get_section_sizes(size, comm.block.size)
        row_offsets = np.cumsum([0] + section_sizes)
        start = int(row_offsets[comm.block.rank])
        end = int(row_offsets[comm.block.rank + 1])

        diag_vals = xp.arange(1, size + 1, dtype=xp.complex128)
        coo = sparse.diags(diag_vals, offsets=0, format="csr")
        local_sp = coo[start:end, :]
        a = DCSX.from_sparray(
            sparray=local_sp,
            local_stack_shape=local_stack_shape,
            symmetry=None,
        )
        a.data = local_sp.data

        # 0-column RHS
        empty_rhs = xp.empty((end - start, 0), dtype=xp.complex128)
        out_empty = a @ empty_rhs
        assert out_empty.shape == local_stack_shape + (end - start, 0)

        # Diagonal-only (no halo peers)
        rhs = xp.ones((end - start, 3), dtype=xp.complex128)
        out = a @ rhs
        expected = diag_vals[start:end, None] * rhs
        expected = xp.broadcast_to(expected, local_stack_shape + expected.shape)
        assert xp.allclose(out, expected)

    def test_matmul_invalid_inputs(
        self,
        size: int,
        local_stack_shape: tuple,
    ):
        """Tests that symmetric DCSX and structurally asymmetric graphs raise ValueError."""
        __, __, a_sym = _create_coo_dcsx(
            size=size,
            local_stack_shape=local_stack_shape,
            symmetry="hermitian",
        )
        start = int(a_sym.row_offsets[comm.block.rank])
        end = int(a_sym.row_offsets[comm.block.rank + 1])
        rhs_local = xp.ones((end - start, 2), dtype=xp.complex128)

        with pytest.raises(ValueError, match="symmetric"):
            _ = a_sym @ rhs_local

        if comm.block.size > 1 and size >= comm.block.size * 2:
            # Strictly upper-triangular entry (row 0, col size-1) with no transpose
            # creates an asymmetric peer graph between rank 0 and rank P-1.
            rows = xp.array([0], dtype=xp.int64)
            cols = xp.array([size - 1], dtype=xp.int64)
            vals = xp.array([1.0 + 0.0j], dtype=xp.complex128)
            coo_asym = sparse.coo_matrix((vals, (rows, cols)), shape=(size, size))
            local_sp = coo_asym.tocsr()[start:end, :]
            a_asym = DCSX.from_sparray(
                sparray=local_sp,
                local_stack_shape=local_stack_shape,
                symmetry=None,
            )
            a_asym.data = local_sp.data

            with pytest.raises(ValueError, match="structurally symmetric"):
                _ = a_asym @ rhs_local


@pytest.mark.mpi(min_size=2)
class TestOperationsDist(TestOperations):
    """Tests all tests of TestOperations in distributed setting."""

    pass
