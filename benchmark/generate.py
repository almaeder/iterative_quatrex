# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""QTBM-backed on-the-fly system matrix and RHS generator for benchmarks."""

import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate
from qttools import NDArray, xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.utils.gpu_utils import free_mempool
from quatrex.core.config import QuatrexConfig, parse_config, setup_context
from quatrex.core.qtbm import QTBM
from quatrex.device import QTBMDevice, create_device


def expand_lattice(device: QTBMDevice, config: QuatrexConfig) -> np.ndarray:
    """Returns the lattice vectors spanning the full partitioned device cell."""
    lattice_vectors = np.array(device.lattice_vectors, dtype=float)
    if config.device.construct_from_unit_cell:
        transport_ind = "abc".index(config.device.transport_direction)
        lattice_vectors[:, transport_ind] *= (
            config.device.num_transport_cells
            * config.device.neighbor_cell_cutoff[transport_ind]
        )
    return lattice_vectors


def read_periodicity(config: QuatrexConfig) -> tuple[bool, bool, bool]:
    """Reads periodic boundary conditions from ``structure.xyz`` if available."""
    structure_file = config.input_dir / "structure.xyz"
    if not structure_file.exists():
        return (False, False, False)

    with open(structure_file, "r", encoding="utf-8") as f:
        f.readline()  # Skip atom count.
        header = f.readline()

    match = re.search(r'pbc="([^"]+)"', header)
    if match is None:
        return (False, False, False)

    pbc = tuple(val.upper() in ("T", "TRUE", "1") for val in match.group(1).split())
    if len(pbc) != 3:
        raise ValueError(f"Expected 3 pbc entries in {structure_file}, got {len(pbc)}.")
    return pbc


class BenchmarkSystem:
    """Wraps ``QTBM`` for on-the-fly distributed system matrix and RHS assembly.

    Overrides ``block_comm_size`` to match the active MPI rank count (so all
    energies are solved one by one across ``comm.block``), disables all
    simulation outputs so existing files are never overwritten, skips
    initializing the direct solver, and optionally overrides
    ``config.qtbm.low_rank_obc``.

    Parameters
    ----------
    name : str
        Human-readable device name (typically the device directory name).
    config : QuatrexConfig
        Parsed and benchmark-configured ``QuatrexConfig``.
    device : QTBMDevice
        Constructed ``QTBMDevice``.
    qtbm : QTBM
        ``QTBM`` instance initialized with ``init_solver=False``.

    """

    def __init__(
        self,
        name: str,
        config: QuatrexConfig,
        device: QTBMDevice,
        qtbm: QTBM,
        *,
        woodbury_obc: bool = False,
    ) -> None:
        self.name = name
        self.config = config
        self.device = device
        self.qtbm = qtbm
        self._woodbury_obc = bool(woodbury_obc)
        self._current_obc_results: dict | None = None
        self._bare_expanded_template: DCSX = (
            self.qtbm.bare_system_matrix.create_expanded_template()
        )
        self.transport_direction = "abc".index(config.device.transport_direction)
        self.lattice_vectors = expand_lattice(device, config)
        self.periodic = read_periodicity(config)

    @classmethod
    def from_config(
        cls,
        device_or_config: Path,
        *,
        low_rank_obc: bool | None = None,
        woodbury_obc: bool = False,
        block_comm_size: int | None = None,
    ) -> "BenchmarkSystem":
        """Loads a device and initializes ``QTBM`` for benchmarking.

        Parameters
        ----------
        device_or_config : Path
            Path to a device directory (containing ``quatrex_config.toml``)
            or directly to a TOML configuration file.
        low_rank_obc : bool, optional
            If provided, overrides ``config.qtbm.low_rank_obc``.
        block_comm_size : int, optional
            Number of ranks in ``comm.block``. Defaults to ``comm.size`` so
            all ranks collaborate on each energy point sequentially.

        Returns
        -------
        BenchmarkSystem
            Ready-to-use on-the-fly system generator.

        """
        device_or_config = Path(device_or_config)
        if device_or_config.is_dir():
            config_path = device_or_config / "quatrex_config.toml"
            name = device_or_config.name
        else:
            config_path = device_or_config
            name = device_or_config.parent.name

        if not config_path.exists():
            raise FileNotFoundError(f"Missing device config: {config_path}")

        config = parse_config(config_path)

        # Solve energies sequentially using all ranks in comm.block.
        config.compute.comm.block_comm_size = (
            comm.size if block_comm_size is None else int(block_comm_size)
        )

        # Allow overriding low_rank_obc from the benchmark script.
        if low_rank_obc is not None:
            config.qtbm.low_rank_obc = bool(low_rank_obc)

        if woodbury_obc and config.qtbm.low_rank_obc:
            raise ValueError(
                "woodbury_obc=True is only applicable for full-OBC systems "
                "(low_rank_obc=False)."
            )

        if woodbury_obc:
            # Skip allocating the dense complex system_matrix in QTBM; the
            # full-OBC operator is formed as LowRankOperator(bare, obc_update).
            config.qtbm.low_rank_obc = True

        # Disable all QTBM observable allocations and outputs.
        config.outputs.transmission = False
        config.outputs.contact_current = False
        config.outputs.qtbm_electron_ldos = False
        config.outputs.excess_electron_density = False
        config.outputs.excess_hole_density = False

        setup_context(config)
        device = create_device(config)
        qtbm = QTBM(config, device, init_solver=False)

        return cls(
            name=name,
            config=config,
            device=device,
            qtbm=qtbm,
            woodbury_obc=woodbury_obc,
        )

    @property
    def comm(self) -> _SubCommunicator:
        """Row-distribution subcommunicator (``comm.block``)."""
        return comm.block

    @property
    def woodbury_obc(self) -> bool:
        """Whether full-OBC is represented via ``LowRankOperator`` / Woodbury."""
        return self._woodbury_obc

    @property
    def low_rank_obc(self) -> bool:
        """Whether QTBM's reduced (bare-matrix) low-rank OBC mode is active."""
        return False if self._woodbury_obc else bool(self.qtbm.low_rank_obc)

    @property
    def bare_system_matrix_is_real(self) -> bool:
        """Whether the bare system matrix (without OBC) uses ``float64``."""
        return bool(self.qtbm.bare_system_matrix.dtype == xp.float64)

    @property
    def system_matrix_is_real(self) -> bool:
        """Whether the assembled system matrix uses ``float64``."""
        if self._woodbury_obc:
            return False
        return bool(self.qtbm.system_matrix_is_real)

    @property
    def n_orbitals(self) -> int:
        """Total number of orbitals in the device."""
        return int(self.device.num_orbitals)

    @property
    def local_rows(self) -> tuple[int, int]:
        """Exclusive ``(start_row, end_row)`` range owned by this rank."""
        return (
            int(self.device.row_offsets[self.comm.rank]),
            int(self.device.row_offsets[self.comm.rank + 1]),
        )

    @property
    def orbital_coordinates(self) -> Any:
        """Global orbital coordinates of shape ``(n_orbitals, 3)``."""
        return self.device.orbital_coordinates

    @contextmanager
    def sparsity_graph(
        self,
        kpoint: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Iterator[DCSX]:
        """Yields an expanded row-block ``DCSX`` with the device sparsity graph.

        Suitable for passing directly to ``verify_partition(..., graph=..., comm=...)``.
        The temporary buffer is freed automatically on exit.
        """
        kpt = np.asarray(kpoint, dtype=np.float64)
        expanded: DCSX | None = None
        try:
            self.qtbm.bare_system_matrix.allocate_data()
            self.qtbm._assemble_bare_system_matrix(kpt, 0.0)
            expanded = self.qtbm.bare_system_matrix.expand_symmetry()
            self.qtbm.bare_system_matrix.free_data()
            yield expanded
        finally:
            if expanded is not None:
                del expanded
            self.qtbm.bare_system_matrix.free_data()
            free_mempool()

    def assemble_h_eff_and_s(
        self,
        kpoint: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[DCSX, DCSX]:
        """Assembles full (unsymmetrized) row-block ``(H_eff, S)`` matrices.

        Here ``H_eff = H + 0.5 * (V S + S V)`` so that
        ``bare_system(E) = E * S - H_eff``.
        """
        kpt = np.asarray(kpoint, dtype=np.float64)
        try:
            self.qtbm.bare_system_matrix.allocate_data()
            self.qtbm.bare_system_matrix.data[:] = 0
            self.qtbm._add_quantity_to_bare(self.device.overlap_matrices, kpt)
            s_full = self.qtbm.bare_system_matrix.expand_symmetry()

            self.qtbm._assemble_bare_system_matrix(kpt, 0.0)
            self.qtbm.bare_system_matrix.data *= -1.0
            h_eff_full = self.qtbm.bare_system_matrix.expand_symmetry()
            return h_eff_full, s_full
        finally:
            self.qtbm.bare_system_matrix.free_data()
            free_mempool()

    def _bcast_complex(self, arr: NDArray | None, root: int, ndim: int) -> NDArray:
        """Broadcasts a complex128 array from ``root`` across ``self.comm`` (NCCL-safe)."""
        if self.comm.size == 1:
            assert arr is not None
            return xp.ascontiguousarray(arr, dtype=xp.complex128)
        shape_buf = np.empty((ndim,), dtype=np.int64)
        if self.comm.rank == root:
            assert arr is not None
            shape_buf[:] = arr.shape
        self.comm.bcast(shape_buf, root=root, backend="device_mpi")
        out = xp.empty(tuple(int(s) for s in shape_buf), dtype=xp.complex128)
        if self.comm.rank == root:
            assert arr is not None
            out[:] = arr
        self.comm.bcast(out.view(xp.float64), root=root)
        return out

    def _assemble_woodbury_obc(
        self,
        obc_results: dict,
        energy_ind: int = 0,
    ) -> tuple[LowRankUpdate | None, NDArray | None]:
        """Builds global OBC ``LowRankUpdate`` and injection-only complex RHS."""
        num_injected, num_reflected = self.qtbm._get_obc_result_info(
            obc_results, energy_ind
        )
        total_num_injected = int(num_injected.sum())
        if total_num_injected == 0:
            return None, None

        n_local = self.local_rows[1] - self.local_rows[0]
        rhs = xp.zeros((n_local, total_num_injected), dtype=xp.complex128, order="F")
        offsets_injected = np.hstack((0, np.cumsum(num_injected)))

        blocks: list[LowRankBlock] = []
        for i, contact in enumerate(self.device.contacts):
            if contact in obc_results:
                obc_result = obc_results[contact]
                local_injection = obc_result.injection[energy_ind][
                    contact.local_contact_positions, :
                ]
                rhs[
                    contact.local_orbital_indices,
                    offsets_injected[i] : offsets_injected[i + 1],
                ] = local_injection

            if int(num_reflected[i]) == 0:
                continue

            is_root = self.comm.rank == contact.root_rank
            u_src = obc_results[contact].reflection[energy_ind] if is_root else None
            v_src = (
                obc_results[contact].phi_inv_reflected[energy_ind] if is_root else None
            )
            eig_src = (
                obc_results[contact].eig_reflected[energy_ind] if is_root else None
            )

            u_c = self._bcast_complex(u_src, contact.root_rank, ndim=2)
            v_c = self._bcast_complex(v_src, contact.root_rank, ndim=2)
            eig_c = self._bcast_complex(eig_src, contact.root_rank, ndim=1)

            orb_idx = xp.asarray(contact.orbital_indices, dtype=xp.int64)
            blocks.append(
                LowRankBlock(
                    row_indices=orb_idx,
                    col_indices=orb_idx,
                    u=u_c,
                    v=v_c,
                    c_inv=-eig_c,
                )
            )

        obc_update = LowRankUpdate.from_blocks(
            blocks,
            shape=(self.n_orbitals, self.n_orbitals),
            dtype=xp.complex128,
        )
        return obc_update, rhs

    def get_rhs_column_groups(
        self,
        *,
        split_contacts: bool = False,
        split_reflected: bool = False,
        is_real_packed: bool = False,
    ) -> list[np.ndarray] | None:
        """Returns 1D column index groups for separate GMRES solves.

        Must be called inside an active ``assemble_energy()`` context.
        Returns ``None`` when ``split_contacts`` is ``False`` (default),
        preserving the single combined GMRES solve.

        Parameters
        ----------
        split_contacts : bool, optional
            If ``True``, separate RHS columns by contact so each contact is
            solved in its own Block GMRES call.
        split_reflected : bool, optional
            If ``True``, further split each contact's injected and reflected
            modes into separate Block GMRES calls. Only valid when
            ``split_contacts=True`` and ``self.low_rank_obc=True``.
        is_real_packed : bool, optional
            Set ``True`` when a real bare matrix keeps the RHS packed as
            ``float64`` with ``2 * n_modes`` columns.

        Returns
        -------
        list[np.ndarray] or None
            List of non-empty 1D integer column index arrays, or ``None`` if
            no splitting is requested.

        """
        if split_reflected and not split_contacts:
            raise ValueError("split_reflected=True requires split_contacts=True.")
        if split_reflected and not self.low_rank_obc:
            raise ValueError(
                "split_reflected=True is only applicable when low_rank_obc=True."
            )
        if not split_contacts:
            return None
        if self._current_obc_results is None:
            raise RuntimeError(
                "get_rhs_column_groups must be called inside assemble_energy()."
            )

        num_injected, num_reflected = self.qtbm._get_obc_result_info(
            self._current_obc_results, energy_ind=0
        )
        total_num_injected = int(num_injected.sum())
        offsets_injected = np.hstack((0, np.cumsum(num_injected)))
        offsets_reflected = total_num_injected + np.hstack(
            (0, np.cumsum(num_reflected))
        )
        scale = 2 if is_real_packed else 1

        groups: list[np.ndarray] = []
        for i in range(len(self.device.contacts)):
            inj = np.arange(
                int(offsets_injected[i]) * scale,
                int(offsets_injected[i + 1]) * scale,
                dtype=np.int64,
            )
            if self.low_rank_obc:
                ref = np.arange(
                    int(offsets_reflected[i]) * scale,
                    int(offsets_reflected[i + 1]) * scale,
                    dtype=np.int64,
                )
            else:
                ref = np.empty(0, dtype=np.int64)

            if split_reflected:
                if inj.size > 0:
                    groups.append(inj)
                if ref.size > 0:
                    groups.append(ref)
            else:
                combined = np.concatenate((inj, ref))
                if combined.size > 0:
                    groups.append(combined)

        return groups

    def recover_full_rank_wavefunction(self, phi: NDArray) -> NDArray:
        """Recovers the full-rank wavefunction from a low-rank OBC bare-system solution.

        Must be called inside an active ``assemble_energy()`` context when
        ``self.low_rank_obc`` is ``True``. Delegates directly to
        ``QTBM._recover_full_rank_wavefunction``.
        """
        if not self.low_rank_obc:
            raise RuntimeError(
                "recover_full_rank_wavefunction is only valid when low_rank_obc=True."
            )
        if self._current_obc_results is None:
            raise RuntimeError(
                "recover_full_rank_wavefunction must be called inside "
                "assemble_energy()."
            )
        return self.qtbm._recover_full_rank_wavefunction(
            phi, self._current_obc_results, energy_ind=0
        )

    @contextmanager
    def assemble_energy(
        self,
        energy: float,
        kpoint: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        expand_low_rank: bool = True,
    ) -> Iterator[tuple[DCSX | LowRankOperator | None, NDArray | None]]:
        """Assembles the row-block system matrix and local RHS on the fly.

        Uses ``QTBM`` directly to compute the bare system matrix, contact
        OBCs, RHS, and (when ``not low_rank_obc``) self-energy insertion.
        When ``low_rank_obc=True`` and ``expand_low_rank=True`` (default),
        yields the expanded full (``symmetry=None``) bare system matrix—
        preserving ``float64`` storage whenever real-matrix optimization
        is active. When ``low_rank_obc=True`` and ``expand_low_rank=False``,
        yields ``qtbm.bare_system_matrix`` directly (upper-triangular with
        persistent ``indptr``/``indices`` buffers for direct-solver
        symbolic analysis reuse, matching ``QTBM.run()``).

        Yields ``(None, None)`` if no modes are injected at ``energy``. All
        temporary ``DCSX`` data buffers are freed on exit.
        """
        kpt = np.asarray(kpoint, dtype=np.float64)
        bare_expanded: DCSX | None = None
        used_system_matrix = False
        try:
            self.qtbm.bare_system_matrix.allocate_data()
            self.qtbm._assemble_bare_system_matrix(kpt, float(energy))

            obc_results = {}
            free_mempool()

            bare_expanded = self.qtbm.bare_system_matrix.expand_symmetry(
                out=self._bare_expanded_template
            )
            for contact in self.device.contacts:
                obc_result = contact.compute_boundary(
                    bare_expanded,
                    list(kpt * 2 * np.pi),
                    return_modes_only=self.qtbm.low_rank_obc,
                )
                if obc_result is not None:
                    obc_results[contact] = obc_result

            self._current_obc_results = obc_results

            if self._woodbury_obc:
                obc_update, rhs = self._assemble_woodbury_obc(obc_results, energy_ind=0)
                if obc_update is None or rhs is None:
                    if comm.rank == 0:
                        warnings.warn(
                            f"Skipping energy {energy} eV since no modes are injected "
                            f"from the contacts."
                        )
                    yield None, None
                    return
                self.qtbm.bare_system_matrix.free_data()
                local_rows = self.local_rows if self.comm.size > 1 else None
                a_op = LowRankOperator(
                    bare_expanded,
                    obc_update,
                    local_rows=local_rows,
                    dtype=xp.complex128,
                )
                yield a_op, rhs
                return

            rhs = self.qtbm._assemble_rhs(obc_results, energy_ind=0)

            if rhs.size == 0:
                if comm.rank == 0:
                    warnings.warn(
                        f"Skipping energy {energy} eV since no modes are injected "
                        f"from the contacts."
                    )
                yield None, None
                return

            if not self.qtbm.low_rank_obc:
                self.qtbm.bare_system_matrix.free_data()

                self.qtbm.system_matrix.allocate_data()
                self.qtbm.system_matrix.data = 0.0
                used_system_matrix = True
                cache_id = id(self.qtbm.bare_system_matrix)
                self.qtbm.system_matrix.add_(bare_expanded, cache_id=cache_id)
                self.qtbm._add_sigma_to_system_matrix(
                    obc_results=obc_results,
                    energy_ind=0,
                )
                self._bare_expanded_template.free_data()
                bare_expanded = None
                yield self.qtbm.system_matrix, rhs
            elif expand_low_rank:
                self.qtbm.bare_system_matrix.free_data()
                yield bare_expanded, rhs
            else:
                self._bare_expanded_template.free_data()
                bare_expanded = None
                yield self.qtbm.bare_system_matrix, rhs
        finally:
            self._current_obc_results = None
            self._bare_expanded_template.free_data()
            if bare_expanded is not None:
                del bare_expanded
            self.qtbm.bare_system_matrix.free_data()
            if used_system_matrix:
                self.qtbm.system_matrix.free_data()
            free_mempool()
