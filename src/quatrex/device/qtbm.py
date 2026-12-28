# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Includes the QTBM device class for electronic transport calculations."""

import warnings

import numpy as np

from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.gpu_utils import free_mempool
from qttools.utils.mpi_utils import get_section_sizes
from quatrex.contact import QTBMContact
from quatrex.core.config import QuatrexConfig
from quatrex.device.base import BaseDevice
from quatrex.device.inputs import load_matrices


class QTBMDevice(BaseDevice):
    """A quantum device for electronic transport calculations.

    Parameters
    ----------
    config : QuatrexConfig
        Configuration object containing input paths, device parameters,
        and computational settings.

    Attributes
    ----------
    config : QuatrexConfig
        Reference to the configuration object.
    orbital_coordinates : NDArray
        Array of orbital coordinates.
    atom_coordinates : NDArray
        Array of atomic coordinates.
    atomic_species : NDArray
        Array of atom symbols for each atom. NOTE: This array is always on the
        host since CuPy does not support string arrays.
    orbital_offsets : NDArray
        Array of cumulative orbital counts, used to map from atoms to
        orbitals. orbital_offsets[i] gives the starting orbital index
        for atom i.
    potential : NDArray, optional
        Array of electrostatic potential for each orbital.
        Can be either None if no potential is provided or a 1D array
        where the 1D index corresponds to the orbital index or the
        atom index depending on the shape of the provided potential.
    contacts : list[QTBMContact]
        List of Contact objects representing the semi-infinite leads
        connected to this device.
    hamiltonians : dict
        Dictionary of Hamiltonian matrices indexed by (i, j, k) lattice
        vectors. Keys are tuples representing the lattice vector
        indices, values are sparse CSR matrices.
    overlap_matrices : dict
        Dictionary of overlap matrices with the same indexing as
        hamiltonians. For orthogonal basis sets, defaults to identity
        matrices.

    """

    def __init__(self, config: QuatrexConfig) -> None:
        super().__init__(config)

        self.are_matrices_complex: bool = False
        self.row_offsets = self._get_row_offsets()
        self._init_hamiltonian()
        self._add_contacts()

    def _get_row_offsets(self) -> NDArray:
        """Computes the row offsets for distributed execution.

        Returns
        -------
        NDArray
            Array of row offsets for each process in the communicator.

        """
        section_sizes, __ = get_section_sizes(
            self.orbital_coordinates.shape[0], comm.block.size
        )
        return np.cumsum([0] + section_sizes)

    def _add_contacts(self):
        """Initializes and attaches contacts to the device.

        Creates Contact objects for each contact defined in the device
        configuration. Each contact represents a semi-infinite lead
        connected to the finite device region, providing boundary
        conditions for transport calculations.

        """

        for contact_config in self.device_config.contacts:
            self.contacts.append(
                QTBMContact(
                    device=self,
                    contact_config=contact_config,
                    sparsity_pattern=self.hamiltonians[(0, 0, 0)],
                    row_offsets=self.row_offsets,
                )
            )

        if comm.rank == 0:
            print(
                f"Device initialized with {len(self.contacts)} contacts.",
                flush=True,
            )

    def _init_hamiltonian(self) -> None:
        """Initializes Hamiltonian and overlap matrices from files.

        Loads sparse matrices from .h5 files in the input directory.
        Files should be named "hamiltonian.h5" and
        "overlap.h5" where the keys are strings of [i,j,k]
        representing lattice vector indices.

        For missing overlap matrices, identity matrices are assumed
        (orthogonal basis). The (0,0,0) Hamiltonian matrix is mandatory
        and its absence raises an error.

        """

        if not (self.config.input_dir / "hamiltonian.h5").exists():
            raise ValueError("Hamiltonian matrix not found.")

        row_start = int(self.row_offsets[comm.block.rank])
        row_end = int(self.row_offsets[comm.block.rank + 1])
        row_slice = (row_start, row_end)

        # NOTE: `load_matrices` enforces that all of them have the same
        # shape.
        self.hamiltonians = load_matrices(
            self.config, "hamiltonian", row_slice=row_slice
        )

        for r in list(self.hamiltonians.keys()):
            h_r = self.hamiltonians[r]
            # assert all hamiltonians are sparse matrices
            if not isinstance(h_r, sparse.spmatrix):
                raise TypeError(
                    f"Hamiltonian matrix at index {r} is not a sparse matrix.\n"
                    f"Matrix type: {type(h_r)}"
                )

            h_r = sparse.csr_matrix(h_r)

            if not h_r.has_canonical_format:
                h_r.sum_duplicates()
                h_r.sort_indices()

            self.hamiltonians[r] = DCSX.from_sparray(
                sparray=h_r,
                symmetry="upper-triangular",
            )
            del h_r
        free_mempool()

        if (self.config.input_dir / "overlap.h5").exists():
            self.overlap_matrices = load_matrices(
                self.config, "overlap", row_slice=row_slice
            )

            expected_shape = (
                self.hamiltonians[(0, 0, 0)].num_rows,
                self.hamiltonians[(0, 0, 0)].num_cols,
            )
            for r in list(self.overlap_matrices.keys()):
                s_r = self.overlap_matrices[r]
                if s_r.shape != expected_shape:
                    raise ValueError(
                        f"Overlap matrix at index {r} has incompatible "
                        "shape with Hamiltonian. Expected "
                        f"{expected_shape}, "
                        f"got {s_r.shape}."
                    )

                # assert all overlap_matrices are sparse matrices
                if not isinstance(s_r, sparse.spmatrix):
                    raise TypeError(
                        f"Overlap matrix at index {r} is not a sparse matrix."
                    )

                s_r = sparse.csr_matrix(s_r)

                if not s_r.has_canonical_format:
                    s_r.sum_duplicates()
                    s_r.sort_indices()

                self.overlap_matrices[r] = DCSX.from_sparray(
                    sparray=s_r,
                    symmetry="upper-triangular",
                )
                del s_r
            free_mempool()

        else:
            if comm.rank == 0:
                warnings.warn(
                    "No overlap matrices found. Assuming identity matrix.",
                )
            local_rows = row_end - row_start
            rows = xp.arange(local_rows, dtype=xp.int32)
            cols = rows + row_start
            data = xp.ones(local_rows, dtype=xp.float64)
            local_eye = sparse.csr_matrix(
                (data, (rows, cols)),
                shape=(local_rows, self.num_orbitals),
            )
            self.overlap_matrices = {
                (0, 0, 0): DCSX.from_sparray(
                    sparray=local_eye,
                    symmetry="upper-triangular",
                )
            }

        # NOTE: `load_matrices` enforces that all of them have the same
        # type.
        self.are_matrices_complex = (
            self.hamiltonians[(0, 0, 0)].dtype == np.complex128
        ) or (self.overlap_matrices[(0, 0, 0)].dtype == np.complex128)

        if (len(self.hamiltonians) == 1) and self.device_config.kpoint_grid != (
            1,
            1,
            1,
        ):
            raise ValueError(
                "The device only has a Gamma point Hamiltonian, "
                "but more than one k-point is configured."
            )

        if comm.rank == 0:
            global_shape = (
                self.hamiltonians[(0, 0, 0)].num_cols,
                self.hamiltonians[(0, 0, 0)].num_cols,
            )
            print(
                f"Loaded {len(self.hamiltonians)} Hamiltonian matrices with shape {global_shape}",
                flush=True,
            )
            print(
                f"Loaded {len(self.overlap_matrices)} overlap matrices with shape {global_shape}",
                flush=True,
            )
