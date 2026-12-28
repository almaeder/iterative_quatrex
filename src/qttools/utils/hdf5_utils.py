# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Includes utility functions for HDF5 operations."""

import re
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

_KEY_PATTERN = re.compile(r"\[[^,\[\]]+,[^,\[\]]+,[^,\[\]]+\]")


def load_hdf5_keys(filename: str | Path) -> list[str]:
    """Reads and validates the hopping-grid keys of an HDF5 matrix dictionary.

    Parameters
    ----------
    filename : str | Path
        The path to the HDF5 file to inspect.

    Returns
    -------
    list[str]
        The validated keys in the format ``"[x,y,z]"``.

    """
    with h5py.File(filename, "r") as f:
        keys = list(f.keys())
        for key in keys:
            if not _KEY_PATTERN.fullmatch(key):
                raise ValueError(f"Key '{key}' must be in the format '[x,y,z]'.")
    return keys


def _load_hdf5_item_sliced(
    item: h5py.Dataset | h5py.Group,
    key: str,
    row_slice: tuple[int, int],
    *,
    triu: bool = False,
    chunk_size: int = 16_000_000,
) -> sparse.spmatrix | np.ndarray:
    """Loads a single row-sliced item from an open HDF5 file."""
    row_start, row_end = int(row_slice[0]), int(row_slice[1])
    local_rows = row_end - row_start
    fmt = item.attrs.get("format", None)

    if fmt == "ndarray":
        arr = item[row_start:row_end, :]
        if triu:
            arr = np.triu(arr, k=row_start)
        return arr

    if fmt not in ("csr", "csc", "coo"):
        raise ValueError(f"Unsupported format '{fmt}' for item '{key}' in HDF5 file.")

    shape = item.attrs.get("shape", None)
    if shape is None:
        raise ValueError(
            f"Missing 'shape' attribute for {fmt} matrix '{key}' in HDF5 file."
        )
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if row_start < 0 or row_end < row_start or row_end > n_rows:
        raise ValueError(
            f"Invalid row_slice ({row_start}, {row_end}) for matrix '{key}' with {n_rows} rows."
        )

    if fmt == "csr":
        indptr = item["indptr"][row_start : row_end + 1]
        nnz0, nnz1 = int(indptr[0]), int(indptr[-1])
        data = item["data"][nnz0:nnz1]
        indices = item["indices"][nnz0:nnz1]
        local_nnz = nnz1 - nnz0
        idx_dtype = sparse.get_index_dtype(maxval=max(local_rows, n_cols, local_nnz))
        local_indptr = (indptr - nnz0).astype(idx_dtype, copy=False)
        mat = sparse.csr_matrix(
            (data, indices.astype(idx_dtype, copy=False), local_indptr),
            shape=(local_rows, n_cols),
        )
        if triu:
            mat = sparse.triu(mat, k=row_start, format="csr")
        return mat

    if fmt == "coo":
        row_ds = item["row"]
        col_ds = item["col"]
        data_ds = item["data"]
        total_nnz = int(row_ds.shape[0])

        rows_parts: list[np.ndarray] = []
        cols_parts: list[np.ndarray] = []
        data_parts: list[np.ndarray] = []

        for start in range(0, total_nnz, chunk_size):
            end = min(start + chunk_size, total_nnz)
            r = row_ds[start:end]
            mask = (r >= row_start) & (r < row_end)
            if not np.any(mask):
                continue

            c = col_ds[start:end]
            d = data_ds[start:end]
            if triu:
                mask &= r <= c
                if not np.any(mask):
                    continue

            rows_parts.append(r[mask] - row_start)
            cols_parts.append(c[mask])
            data_parts.append(d[mask])

        if rows_parts:
            rows = np.concatenate(rows_parts)
            cols = np.concatenate(cols_parts)
            data = np.concatenate(data_parts)
        else:
            rows = np.empty(0, dtype=row_ds.dtype)
            cols = np.empty(0, dtype=col_ds.dtype)
            data = np.empty(0, dtype=data_ds.dtype)

        idx_dtype = sparse.get_index_dtype(maxval=max(local_rows, n_cols, len(data)))
        return sparse.coo_matrix(
            (
                data,
                (
                    rows.astype(idx_dtype, copy=False),
                    cols.astype(idx_dtype, copy=False),
                ),
            ),
            shape=(local_rows, n_cols),
        )

    # fmt == "csc"
    indptr = item["indptr"][:]
    indices_ds = item["indices"]
    data_ds = item["data"]
    total_nnz = int(indices_ds.shape[0])

    rows_parts = []
    cols_parts = []
    data_parts = []

    for start in range(0, total_nnz, chunk_size):
        end = min(start + chunk_size, total_nnz)
        r = indices_ds[start:end]
        mask = (r >= row_start) & (r < row_end)
        if not np.any(mask):
            continue

        pos = start + np.flatnonzero(mask)
        r_sel = r[mask]
        c_sel = np.searchsorted(indptr, pos, side="right") - 1
        d_sel = data_ds[start:end][mask]
        if triu:
            u_mask = r_sel <= c_sel
            if not np.any(u_mask):
                continue
            r_sel = r_sel[u_mask]
            c_sel = c_sel[u_mask]
            d_sel = d_sel[u_mask]

        rows_parts.append(r_sel - row_start)
        cols_parts.append(c_sel)
        data_parts.append(d_sel)

    if rows_parts:
        rows = np.concatenate(rows_parts)
        cols = np.concatenate(cols_parts)
        data = np.concatenate(data_parts)
    else:
        rows = np.empty(0, dtype=indices_ds.dtype)
        cols = np.empty(0, dtype=indices_ds.dtype)
        data = np.empty(0, dtype=data_ds.dtype)

    idx_dtype = sparse.get_index_dtype(maxval=max(local_rows, n_cols, len(data)))
    return sparse.coo_matrix(
        (
            data,
            (
                rows.astype(idx_dtype, copy=False),
                cols.astype(idx_dtype, copy=False),
            ),
        ),
        shape=(local_rows, n_cols),
    )


def load_hdf5_dict(
    filename: str | Path,
    row_slice: tuple[int, int] | None = None,
    keys_filter: set[str] | None = None,
    triu: bool = False,
    chunk_size: int = 16_000_000,
) -> dict:
    """Loads the given HDF5 file and returns its contents as a dictionary.
    The dictionary values can be either numpy arrays or scipy sparse matrices in CSR,
    COO, or CSC format. The dictionary keys should be strings in the format "[x,y,z]",
    where x, y, and z are the coordinates of the corresponding matrix in the hopping grid.

    Parameters
    ----------
    filename : str | Path
        The path to the HDF5 file to load.
    row_slice : tuple[int, int] | None, optional
        If provided, only loads global rows in `[row_start, row_end)` and shifts
        row indices by `-row_start`. Sparse matrices are loaded in chunks to
        avoid materializing the full global matrix in memory.
    keys_filter : set[str] | None, optional
        If provided, only loads datasets whose string key is in `keys_filter`
        (all keys in the file are still validated for format).
    triu : bool, optional
        If True, keeps only upper-triangular entries with respect to global
        coordinates (`global_row <= global_col`). Default is False.
    chunk_size : int, optional
        Number of sparse entries to read per chunk when `row_slice` is set for
        COO/CSC datasets. Default is 16_000_000.

    Returns
    -------
    dict
        A dictionary containing the contents of the HDF5 file.

    """
    with h5py.File(filename, "r") as f:

        matrix_dict = {}

        for key in f.keys():

            # Validate the key format (should be a string in the format "[x,y,z]"")
            if not _KEY_PATTERN.fullmatch(key):
                raise ValueError(f"Key '{key}' must be in the format '[x,y,z]'.")

            if keys_filter is not None and key not in keys_filter:
                continue

            # Load the item and determine its format
            item = f[key]
            if row_slice is not None:
                matrix_dict[key] = _load_hdf5_item_sliced(
                    item,
                    key,
                    row_slice,
                    triu=triu,
                    chunk_size=chunk_size,
                )
                continue

            fmt = item.attrs.get("format", None)

            if fmt == "ndarray":
                arr = item[:]
                matrix_dict[key] = np.triu(arr) if triu else arr

            elif fmt == "csr" or fmt == "csc" or fmt == "coo":

                # If the format is a sparse matrix, we load the shape attribue
                shape = item.attrs.get("shape", None)

                if shape is None:
                    raise ValueError(
                        f"Missing 'shape' attribute for {fmt} matrix '{key}' in HDF5 file."
                    )

                # Depending on the format, the correct sparse matrix is constructed
                # from the corresponding datasets
                if fmt == "csr":
                    mat = sparse.csr_matrix(
                        (item["data"][:], item["indices"][:], item["indptr"][:]),
                        shape=shape,
                    )
                elif fmt == "coo":
                    mat = sparse.coo_matrix(
                        (item["data"][:], (item["row"][:], item["col"][:])), shape=shape
                    )
                elif fmt == "csc":
                    mat = sparse.csc_matrix(
                        (item["data"][:], item["indices"][:], item["indptr"][:]),
                        shape=shape,
                    )
                matrix_dict[key] = sparse.triu(mat) if triu else mat

            else:
                raise ValueError(
                    f"Unsupported format '{fmt}' for item '{key}' in HDF5 file."
                )

    return matrix_dict


def save_hdf5_dict(filename: str, data: dict):
    """Saves a dictionary to an HDF5 file.
    The dictionary values can be either numpy arrays or scipy sparse matrices in CSR, COO, or CSC format.
    The dictionary keys should be strings in the format "[x,y,z]", where x, y, and z are the coordinates
    of the corresponding matrix in the hopping grid.

    Parameters
    ----------
    filename : str
        The name of the HDF5 file to save the dictionary to.
    data : dict
        The dictionary to save.

    Returns
    -------
    None

    """

    # Validate if the keys and values in the dictionary are of the correct type and format
    for key, mat in data.items():

        if not isinstance(key, str):
            raise TypeError(
                f"Keys in the dictionary must be strings, got {type(key)} for key '{key}'."
            )

        if not re.fullmatch(r"\[[^,\[\]]+,[^,\[\]]+,[^,\[\]]+\]", key):
            raise ValueError(f"Key '{key}' must be in the format [x,y,z].")

        if not isinstance(
            mat, (sparse.csr_matrix, sparse.coo_matrix, sparse.csc_matrix, np.ndarray)
        ):
            raise TypeError(
                f"Unsupported data type {type(mat)} for key '{key}'. "
                f"Supported types are: scipy.sparse.csr_matrix, scipy.sparse.coo_matrix, "
                f"scipy.sparse.csc_matrix, and numpy.ndarray."
            )

    # Save the dictionary to the HDF5 file, storing the format and shape information as attributes
    with h5py.File(filename, "w") as f:
        for key, mat in data.items():

            if isinstance(
                mat, (sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix)
            ):
                # If the matrix is a sparse matrix, a group is created and the format and shape informations
                # are stored as attributes
                grp = f.create_group(key)
                grp.attrs["format"] = mat.format
                grp.attrs["shape"] = mat.shape

                # Depending on the format, the correct datasets are created for the sparse matrix data
                if isinstance(mat, (sparse.csr_matrix, sparse.csc_matrix)):
                    grp.create_dataset("data", data=mat.data, compression="gzip")
                    grp.create_dataset("indices", data=mat.indices, compression="gzip")
                    grp.create_dataset("indptr", data=mat.indptr, compression="gzip")
                else:
                    grp.create_dataset("data", data=mat.data, compression="gzip")
                    grp.create_dataset("row", data=mat.row, compression="gzip")
                    grp.create_dataset("col", data=mat.col, compression="gzip")

            elif isinstance(mat, np.ndarray):
                # If the matrix is a dense numpy array, it is directly stored as a
                # dataset with the format information as an attribute
                dset = f.create_dataset(key, data=mat, compression="gzip")
                dset.attrs["format"] = "ndarray"

            else:
                raise TypeError(
                    f"Unsupported data type {type(mat)} for key '{key}'. "
                    f"Supported types are: scipy.sparse.csr_matrix, scipy.sparse.coo_matrix, "
                    f"scipy.sparse.csc_matrix, and numpy.ndarray."
                )
