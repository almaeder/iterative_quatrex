# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark two-level Overlapping Schwarz + Hk-GenEO Coarse + Block GMRES."""

import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure sibling generate.py in tmp/ is importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate

from qtmg.basis import (
    BasisBuilder,
    CoarsePreconditioner,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    ShiftInvertEigenSolver,
)
from qtmg.gmres.gmres import gmres
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.partitioning.verification import verify_partition
from qtmg.partitioning.visualization import plot_overlapping_partition
from qtmg.pipelines import two_level_preconditioner
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import xp
from qttools.utils.gpu_utils import get_host
from qttools.wave_function_solver.solver import WFSolver
from quatrex.core.config import parse_config, setup_context

if xp.__name__ == "cupy":
    from cupyx.scipy.linalg import lu_factor as _lu_factor
    from cupyx.scipy.linalg import lu_solve as _lu_solve
else:
    from scipy.linalg import lu_factor as _lu_factor
    from scipy.linalg import lu_solve as _lu_solve
from qttools.profiling import Profiler


class _DenseLUSolver(WFSolver):
    """Dense LU solver with factorization caching when reuse_factorization=True."""

    def __init__(self) -> None:
        self._lu = None

    def solve(
        self,
        a,
        b,
        reuse_analysis: bool = False,
        reuse_factorization: bool = False,
    ):
        del reuse_analysis
        if not reuse_factorization or self._lu is None:
            self._lu = _lu_factor(a.toarray())
        return _lu_solve(self._lu, b)


def _expand_lattice(device, config) -> np.ndarray:
    """Returns the lattice vectors spanning the full partitioned device cell."""
    lattice_vectors = np.array(device.lattice_vectors, dtype=float)
    if config.device.construct_from_unit_cell:
        transport_ind = "abc".index(config.device.transport_direction)
        lattice_vectors[:, transport_ind] *= (
            config.device.num_transport_cells
            * config.device.neighbor_cell_cutoff[transport_ind]
        )
    return lattice_vectors


def _read_periodicity(config) -> tuple[bool, bool, bool]:
    """Reads periodic boundary conditions from structure.xyz if available."""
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


def _infer_partitions(
    lattice_vectors: np.ndarray,
    domain_size: float,
    transport_direction: int = 0,
) -> tuple[int, int, int]:
    """Infers a 1D transport-axis partition count from target domain length."""
    length = float(np.linalg.norm(lattice_vectors[transport_direction]))
    n_splits = max(1, round(length / domain_size))
    partitions = [1, 1, 1]
    partitions[transport_direction] = n_splits
    return (partitions[0], partitions[1], partitions[2])


def run_benchmark(
    device_dir: Path,
    energies: list[float],
    overlap_distances: Sequence[float],
    domain_sizes: Sequence[float],
    cap_strengths: Sequence[float],
    n_modes_list: Sequence[int],
    *,
    coarse_n_modes: int | None = None,
    restrictions: Sequence[str] = ("galerkin",),
    two_level_modes: Sequence[str] = ("vcycle",),
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
) -> None:
    """Runs the two-level Schwarz + Hk-GenEO Coarse + Block GMRES benchmark."""
    config_path = (
        device_dir / "quatrex_config.toml" if device_dir.is_dir() else device_dir
    )
    if not config_path.exists():
        print(f"Skipping missing device config: {config_path}", flush=True)
        return

    plot_path = (
        Path("/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/dev/plots")
        / device_dir.name
    )
    plot_path.mkdir(parents=True, exist_ok=True)

    config = parse_config(config_path)
    setup_context(config)
    transport_direction = "abc".index(config.device.transport_direction)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=plot_path / f"two_level_benchmark_{device_dir.name}.out",
    )

    with profiler.profile_range("generate_inputs", level="default"):
        # h, s, _, _, full_systems, all_rhs, device = generate.generate_inputs(
        #     config_path, energies=energies
        # )
        h, s, device = generate.generate_device(config_path)

    # assert len(full_systems) == len(all_rhs) == len(energies)

    # Match generate.py: bare_system = E * S - H_eff with H_eff = H + (V S + S V) / 2.
    h_eff = h + 0.5 * (
        s.multiply(device.potential[:, xp.newaxis])
        + s.multiply(device.potential[xp.newaxis, :])
    )

    orbital_coordinates = device.orbital_coordinates
    lattice_vectors = _expand_lattice(device, config)
    periodic = _read_periodicity(config)
    # ref_matrix = next((a for a in full_systems if a is not None), None)
    ref_matrix = h_eff

    for overlap in overlap_distances:
        for domain_size in domain_sizes:
            partitions = _infer_partitions(
                lattice_vectors, domain_size, transport_direction=transport_direction
            )
            partition = partition_orbitals(
                orbital_coordinates,
                lattice_vectors,
                partitions,
                periodic=periodic,
            )
            overlapping = add_overlap(
                partition,
                orbital_coordinates,
                lattice_vectors,
                overlap_distance=overlap,
            )

            report = verify_partition(
                overlapping,
                orbital_coordinates,
                lattice_vectors,
                graph=ref_matrix,
                emit_warnings=True,
            )
            if not report.ok:
                raise RuntimeError(
                    f"Partition verification failed for {device_dir.name}: {report.errors}"
                )

            fig_part = plot_overlapping_partition(
                orbital_coordinates,
                lattice_vectors,
                overlapping,
                path=str(
                    plot_path
                    / f"overlapping_partition_dom{domain_size}_ov{overlap}.png"
                ),
            )
            plt.close(fig_part)

            # Solve the local (H_eff, S) generalized eigenproblems once per partition,
            # keeping a coarse-grained subset of modes around the energy sweep midpoint
            # so the cached LocalSpectrum stays bounded in memory while supporting reuse.
            mid_energy = 0.5 * (min(energies) + max(energies))
            n_coarse_keep = (
                max(max(n_modes_list, default=0) * 4, 200)
                if coarse_n_modes is None
                else coarse_n_modes
            )

            t_spec0 = time.perf_counter()
            builder = BasisBuilder(
                overlapping,
                HamiltonianOverlapProblem(h_eff, s),
                ShiftInvertEigenSolver(
                    _DenseLUSolver,
                    shift=mid_energy,
                    n_modes=n_coarse_keep,
                ),
            )
            builder.compute_spectrum()
            t_spec = time.perf_counter() - t_spec0
            print(
                f"[{device_dir.name}] Computed local spectrum on {overlapping.n_domains} "
                f"domains (splits={partitions}, ov={overlap} Å, "
                f"coarse_n_modes={n_coarse_keep}) in {t_spec:.2f}s",
                flush=True,
            )

            # Print the coarse eigenvalue range for debugging
            min_coarse_eigenvalue = xp.real(
                xp.min(xp.asarray(builder._spectrum.eigenvalues))
            )
            max_coarse_eigenvalue = xp.real(
                xp.max(xp.asarray(builder._spectrum.eigenvalues))
            )
            print(
                f"[{device_dir.name}] Coarse eigenvalue range: [{min_coarse_eigenvalue:.3e}, {max_coarse_eigenvalue:.3e}]",
                flush=True,
            )

            # Assert that the min/max is outside the energy sweep range
            if min_coarse_eigenvalue > max(energies) or max_coarse_eigenvalue < min(
                energies
            ):
                raise RuntimeError(
                    f"Coarse eigenvalue range [{min_coarse_eigenvalue:.3e}, {max_coarse_eigenvalue:.3e}] "
                    f"does not cover energy sweep range [{min(energies):.3e}, {max(energies):.3e}]"
                )

            for cap_strength in cap_strengths:
                schwarz = SchwarzPreconditioner(
                    overlapping,
                    _DenseLUSolver,
                    cap_strength=cap_strength,
                    mode="ras",
                )

                for n_modes in n_modes_list:
                    for restriction in restrictions:
                        for two_level_mode in two_level_modes:
                            valid_energies = []
                            iters = []
                            residuals = []

                            # for energy, a_mat, rhs in zip(
                            #     energies, full_systems, all_rhs
                            # ):
                            for energy in energies:
                                _, _, full_systems, all_rhs = generate.generate_system(
                                    device, h, s, energies=[energy]
                                )

                                a_mat, rhs = full_systems[0], all_rhs[0]

                                if a_mat is None or rhs is None:
                                    continue

                                t_b0 = time.perf_counter()
                                basis = builder.build(
                                    selector=NearestModesSelector(
                                        target_energy=energy,
                                        n_modes=n_modes,
                                    )
                                )
                                t_basis = time.perf_counter() - t_b0

                                # Print the min and max selected eigenvalues for debugging
                                min_eigenvalue = xp.min(xp.asarray(basis.eigenvalues))
                                max_eigenvalue = xp.max(xp.asarray(basis.eigenvalues))
                                print(
                                    f"[{device_dir.name}] Energy={energy:.3f} eV | "
                                    f"Selected {basis.n_coarse} coarse modes "
                                    f"with eigenvalues in [{min_eigenvalue:.3e}, {max_eigenvalue:.3e}]",
                                    flush=True,
                                )

                                coarse = CoarsePreconditioner(
                                    basis,
                                    _DenseLUSolver,
                                    restriction=restriction,
                                )
                                precond = two_level_preconditioner(
                                    schwarz,
                                    coarse,
                                    mode=two_level_mode,
                                )

                                t_p0 = time.perf_counter()
                                precond.preprocess(a_mat)
                                t_pre = time.perf_counter() - t_p0

                                t_s0 = time.perf_counter()
                                _, info, history, col_residuals = gmres(
                                    a_mat,
                                    rhs,
                                    rtol=rtol,
                                    restart=restart,
                                    maxiter=maxiter,
                                    M=precond,
                                    precond_side="right",
                                    debug=True,
                                )
                                t_solve = time.perf_counter() - t_s0

                                rhs_norms = xp.linalg.norm(rhs, axis=0)
                                max_rel_res = float(
                                    get_host(xp.max(col_residuals / rhs_norms))
                                )
                                n_iter = max(
                                    (len(h_col) for h_col in history), default=0
                                )

                                print(
                                    f"[{device_dir.name}] E={energy:.3f} eV | "
                                    f"splits={partitions} ov={overlap} cap={cap_strength} "
                                    f"n_modes={n_modes} n_coarse={basis.n_coarse} "
                                    f"restr={restriction} 2lvl={two_level_mode} | "
                                    f"rhs_cols={rhs.shape[1]} converged={info == 0} "
                                    f"iters={n_iter} max_rel_res={max_rel_res:.3e} "
                                    f"(basis={t_basis:.2f}s, pre={t_pre:.2f}s, "
                                    f"solve={t_solve:.2f}s)",
                                    flush=True,
                                )

                                valid_energies.append(energy)
                                iters.append(n_iter)
                                residuals.append(max_rel_res)

                            if not valid_energies:
                                continue

                            fig, axes = plt.subplots(2, 1, sharex=True)
                            axes[0].plot(valid_energies, iters, marker="o")
                            axes[0].set_ylabel("GMRES iterations")
                            axes[0].set_ylim(bottom=0)
                            axes[0].grid()

                            axes[1].plot(valid_energies, residuals, marker="o")
                            axes[1].set_xlabel("Energy (eV)")
                            axes[1].set_ylabel("Max relative residual")
                            axes[1].set_yscale("log")
                            axes[1].grid()

                            fig.suptitle(
                                f"{device_dir.name}: splits={partitions}, "
                                f"overlap={overlap} Å, cap={cap_strength} eV, "
                                f"n_modes={n_modes}, {restriction}/{two_level_mode}"
                            )
                            fig.tight_layout()
                            fig.savefig(
                                plot_path
                                / (
                                    f"two_level_iterations_dom{domain_size}_ov{overlap}"
                                    f"_cap{cap_strength}_m{n_modes}"
                                    f"_{restriction}_{two_level_mode}.png"
                                ),
                                dpi=300,
                            )
                            plt.close(fig)


if __name__ == "__main__":
    test_device_paths = [
        Path(
            "/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/examples/cp2k/graphene/qtbm"
        ),
        Path(
            "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_2808a_29088o"
        ),
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_9072a_78912o"
        # ),
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_21600a_178560o"
        # ),
    ]

    test_energies = [float(e) for e in np.linspace(0.6, 1, 10)]

    for path in test_device_paths:
        run_benchmark(
            path,
            energies=test_energies,
            overlap_distances=[13.0],
            domain_sizes=[20.0],
            cap_strengths=[0.5],
            n_modes_list=[50],
            restrictions=["galerkin"],
            two_level_modes=["vcycle"],
        )
