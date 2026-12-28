# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from qttools.utils.hdf5_utils import load_hdf5_dict, load_hdf5_keys, save_hdf5_dict


def test_save_load_h5(tmp_path: Path):
    """Test the hdf5 save and load functions."""

    dict = {
        "[0,0,0]": np.random.rand(10, 10),
        "[1,0,0]": sps.random(10, 10, density=0.5, format="csr"),
        "[0,1,0]": sps.random(10, 10, density=0.5, format="coo"),
        "[0,0,1]": sps.random(10, 10, density=0.5, format="csc"),
    }
    save_hdf5_dict(tmp_path / "dict.h5", dict)

    assert set(load_hdf5_keys(tmp_path / "dict.h5")) == set(dict.keys())
    loaded_dict = load_hdf5_dict(tmp_path / "dict.h5")

    for key in dict.keys():
        if isinstance(dict[key], sps.spmatrix):
            assert np.allclose(dict[key].toarray(), loaded_dict[key].toarray())
        else:
            assert np.allclose(dict[key], loaded_dict[key])


@pytest.mark.parametrize("triu", [False, True])
@pytest.mark.parametrize("row_slice", [(0, 4), (4, 9), (9, 12), (5, 5)])
def test_load_hdf5_dict_row_slice(
    tmp_path: Path,
    triu: bool,
    row_slice: tuple[int, int],
):
    """Tests row-sliced, chunked, and key-filtered HDF5 loading across all formats."""
    rng = np.random.default_rng(42)
    n = 12

    # Unsorted COO to verify chunked loading does not assume sorted rows.
    coo_base = sps.random(n, n, density=0.4, format="coo", random_state=rng)
    perm = rng.permutation(coo_base.nnz)
    unsorted_coo = sps.coo_matrix(
        (coo_base.data[perm], (coo_base.row[perm], coo_base.col[perm])),
        shape=(n, n),
    )

    data = {
        "[0,0,0]": rng.random((n, n)),
        "[1,0,0]": sps.random(n, n, density=0.4, format="csr", random_state=rng),
        "[0,1,0]": unsorted_coo,
        "[0,0,1]": sps.random(n, n, density=0.4, format="csc", random_state=rng),
    }
    path = tmp_path / "sliced.h5"
    save_hdf5_dict(path, data)

    keys_filter = {"[0,0,0]", "[1,0,0]", "[0,1,0]", "[0,0,1]"}
    loaded = load_hdf5_dict(
        path,
        row_slice=row_slice,
        keys_filter=keys_filter,
        triu=triu,
        chunk_size=7,
    )
    assert set(loaded.keys()) == keys_filter

    r0, r1 = row_slice
    for key, orig in data.items():
        ref = orig.toarray() if isinstance(orig, sps.spmatrix) else orig
        if triu:
            ref = np.triu(ref)
        ref_slice = ref[r0:r1, :]

        got = (
            loaded[key].toarray()
            if isinstance(loaded[key], sps.spmatrix)
            else loaded[key]
        )
        assert got.shape == (r1 - r0, n)
        assert np.allclose(got, ref_slice)

    # Verify keys_filter drops excluded keys.
    filtered = load_hdf5_dict(
        path,
        row_slice=row_slice,
        keys_filter={"[0,1,0]"},
        triu=triu,
        chunk_size=7,
    )
    assert list(filtered.keys()) == ["[0,1,0]"]
