# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Runtime verification of the orbital partitioning.

The checks come in four layers:

1. core partition: ownership, empty domains, load balance,
2. overlap: index sets, distances, partition of unity,
3. graph (needs the matrix): couplings leaving the extended sets,
   neighboring domains, periodic flags, symmetry of the pattern,
4. contacts (needs the contact orbitals): split contacts and contacts that
   reach into the overlap of a domain that does not own them.

Errors mean that an invariant is broken (a bug). Warnings mean that the
setup is probably not what was intended.

"""

import warnings
from dataclasses import dataclass, field

import numpy as np

from qtmg.partitioning.contact import ContactOrbitals
from qtmg.partitioning.core_partitioner import Partition, fractional_coordinates
from qtmg.partitioning.overlap_addition import (
    OverlappingPartition,
    _distance_to_core,
    _gather_row_counts,
)
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import get_host

profiler = Profiler()


class PartitionError(Exception):
    """Raised if a partitioning invariant is broken."""


@dataclass(frozen=True)
class Issue:
    """A finding of the verification.

    Attributes
    ----------
    severity : str
        Either "error" or "warning".
    code : str
        Short identifier of the check.
    message : str
        Human readable description.

    """

    severity: str
    code: str
    message: str


@dataclass
class VerificationReport:
    """Result of the verification.

    Attributes
    ----------
    issues : list[Issue]
        All errors and warnings found.
    stats : dict
        Numbers collected on the way (sizes, reach, neighbors, ...).

    """

    issues: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def errors(self) -> list:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True if no error was found."""
        return not self.errors

    def error(self, code: str, message: str) -> None:
        self.issues.append(Issue("error", code, message))

    def warn(self, code: str, message: str) -> None:
        self.issues.append(Issue("warning", code, message))

    def summary(self) -> str:
        """Human readable overview of the findings and statistics."""
        lines = [
            f"Partition verification: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s)"
        ]
        for issue in self.issues:
            lines.append(
                f"  {issue.severity.upper():7s} [{issue.code}] {issue.message}"
            )
        if "n_core" in self.stats:
            lines.append(f"  core orbitals per domain: {self.stats['n_core']}")
        if "overlap_reach" in self.stats:
            reach = [round(r, 3) for r in self.stats["overlap_reach"]]
            lines.append(f"  overlap reach per domain (Å): {reach}")
        return "\n".join(lines)


def _iter_edges(pattern, max_nnz: int = 1 << 24):
    """Yields the edges of a CSR matrix in chunks of bounded size.

    Parameters
    ----------
    pattern : sparse matrix
        CSR matrix of shape (n_orbitals, n_orbitals).
    max_nnz : int, optional
        Approximate number of entries per chunk.

    Yields
    ------
    tuple[NDArray, NDArray]
        The row and column indices of the entries of one chunk.

    """
    n = pattern.shape[0]
    step = max(1, max_nnz * n // max(pattern.nnz, 1))
    for start in range(0, n, step):
        stop = min(start + step, n)
        pointer = pattern.indptr[start : stop + 1]
        columns = pattern.indices[int(pointer[0]) : int(pointer[-1])]
        rows = xp.repeat(xp.arange(start, stop), xp.diff(pointer))
        yield rows, columns


def _label(c: int, name: str) -> str:
    """Name of a contact for messages."""
    return f"contact {c} ({name})" if name else f"contact {c}"


def _check_core(
    report: VerificationReport, partition: Partition, max_imbalance: float
) -> None:
    """Checks that the core partitioning is a proper partition.

    Parameters
    ----------
    report : VerificationReport
        The report to add the findings to.
    partition : Partition
        The core partitioning.
    max_imbalance : float
        Largest allowed ratio of the biggest domain to the mean size.

    """
    owner = partition.owner
    n = int(owner.size)

    counts = xp.bincount(xp.concatenate(partition.core_indices), minlength=n)
    if counts.size != n or bool((counts != 1).any()):
        report.error(
            "core-coverage", "core_indices do not hold every orbital exactly once."
        )
        return

    for k, indices in enumerate(partition.core_indices):
        if indices.size and bool((owner[indices] != k).any()):
            report.error(
                "core-owner", f"core_indices of domain {k} disagree with owner."
            )

    sizes = np.array([int(i.size) for i in partition.core_indices])
    report.stats["n_core"] = sizes.tolist()

    empty = np.flatnonzero(sizes == 0)
    if empty.size:
        report.warn("empty-domain", f"domains {empty.tolist()} have no orbitals.")

    imbalance = float(sizes.max() / sizes.mean())
    report.stats["imbalance"] = imbalance
    if imbalance > max_imbalance:
        report.warn(
            "load-imbalance",
            f"the largest domain is {imbalance:.2f}x the mean size "
            f"(limit {max_imbalance:g}).",
        )


def _check_overlap(
    report: VerificationReport, overlapping: OverlappingPartition, atol: float
) -> None:
    """Checks the extended index sets, the distances and the weights.

    Parameters
    ----------
    report : VerificationReport
        The report to add the findings to.
    overlapping : OverlappingPartition
        The partition with overlap.
    atol : float
        Absolute tolerance for the partition of unity.

    """
    partition = overlapping.core
    n = int(partition.owner.size)

    total = xp.zeros(n)
    consistent = True
    reach, n_overlap = [], []
    for k in range(overlapping.n_domains):
        ext = overlapping.indices[k]
        distance = overlapping.distances[k]
        weight = overlapping.weights[k]
        core = partition.core_indices[k]
        n_core = overlapping.n_core(k)

        if ext.size < n_core or not bool((ext[:n_core] == core).all()):
            report.error(
                "overlap-core-prefix", f"domain {k}: core orbitals do not come first."
            )
            consistent = False
            continue
        if ext.size and int(xp.bincount(ext, minlength=n).max()) > 1:
            report.error("overlap-duplicates", f"domain {k}: duplicate orbitals.")
            consistent = False
            continue
        if distance.shape != ext.shape or weight.shape != ext.shape:
            report.error(
                "overlap-shape", f"domain {k}: distances/weights do not match indices."
            )
            consistent = False
            continue

        if bool((distance[:n_core] != 0).any()) or bool((distance < 0).any()):
            report.error(
                "overlap-distance",
                f"domain {k}: distances must be 0 in the core and >= 0.",
            )
        if ext.size and (float(weight.min()) < -atol or float(weight.max()) > 1 + atol):
            report.error("weights-range", f"domain {k}: weights outside [0, 1].")
        if n_core and bool((weight[:n_core] <= 0).any()):
            report.error(
                "weights-core", f"domain {k}: core orbitals with non-positive weight."
            )

        total[ext] += weight
        reach.append(float(distance.max()) if distance.size else 0.0)
        n_overlap.append(int(ext.size - n_core))

        limit = overlapping.overlap_distance
        if limit is not None and reach[-1] > limit + atol:
            report.error(
                "overlap-exceeded",
                f"domain {k}: overlap reaches {reach[-1]:.4g} Å, "
                f"requested {limit:g} Å.",
            )

    if consistent and float(abs(total - 1).max()) > atol:
        report.error(
            "weights-sum",
            f"partition of unity is off by up to {float(abs(total - 1).max()):.3g}.",
        )

    report.stats["n_overlap"] = n_overlap
    report.stats["overlap_reach"] = reach


def _to_unit_csr(graph) -> sparse.csr_matrix:
    """Converts a sparse matrix or full DCSX into a unit-entry float64 CSR pattern."""
    if isinstance(graph, DCSX):
        if graph.symmetry is not None:
            raise ValueError(
                "Graph must be a full matrix (symmetry=None) for verification."
            )
        if graph._csx._data is not None:
            pattern = abs(graph.tocsr()).astype(xp.float64)
            pattern.eliminate_zeros()
            pattern.data[:] = 1.0
            return pattern
        row_ptr = xp.searchsorted(graph.row_ind, xp.arange(graph.num_rows + 1)).astype(
            graph.index_type
        )
        return sparse.csr_matrix(
            (xp.ones(graph.nnz, dtype=xp.float64), graph.col_ind, row_ptr),
            shape=(graph.num_rows, graph.num_cols),
        )
    pattern = abs(graph).tocsr().astype(xp.float64)
    pattern.eliminate_zeros()
    pattern.data[:] = 1.0
    return pattern


def _check_graph(
    report: VerificationReport,
    overlapping: OverlappingPartition,
    graph,
    fractional: NDArray,
    lattice_vectors: np.ndarray,
    comm: _SubCommunicator | None = None,
    row_offsets: np.ndarray | None = None,
) -> None:
    """Checks the partitioning against the sparsity pattern of the matrix.

    Parameters
    ----------
    report : VerificationReport
        The report to add the findings to.
    overlapping : OverlappingPartition
        The partition with overlap.
    graph : sparse matrix or DCSX
        Matrix of shape ``(n_orbitals, n_orbitals)`` in serial mode, or
        row-distributed ``(n_local, n_orbitals)`` when ``comm`` is
        provided with ``comm.size > 1``.
    fractional : NDArray
        Fractional orbital coordinates (wrapped along periodic axes)
        with shape: (n_orbitals, 3)
    lattice_vectors : np.ndarray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    comm : _SubCommunicator, optional
        Subcommunicator when ``graph`` is row-distributed.
    row_offsets : np.ndarray, optional
        Cumulative row offsets across ``comm`` when distributed.

    """
    partition = overlapping.core
    owner = partition.owner
    n = int(owner.size)
    n_domains = partition.n_domains
    is_distributed = comm is not None and comm.size > 1

    if is_distributed:
        assert comm is not None and row_offsets is not None
        row_start = int(row_offsets[comm.rank])
        row_end = int(row_offsets[comm.rank + 1])
    else:
        row_start = 0
        row_end = n

    # Pattern with unit entries; explicit zeros are not edges.
    pattern = _to_unit_csr(graph)

    if not is_distributed:
        asymmetric = pattern - pattern.T
        asymmetric.eliminate_zeros()
        if asymmetric.nnz:
            report.warn(
                "graph-asymmetric",
                f"the graph is not structurally symmetric ({asymmetric.nnz} unmatched "
                "entries); hop overlaps and neighbors assume that it is.",
            )
    else:
        assert comm is not None
        # O(N) randomized probe: P == P^T iff P v == P^T v for random v.
        probe = xp.asarray(
            np.random.default_rng(0).standard_normal(n), dtype=xp.float64
        )
        if row_end > row_start:
            u_local = pattern @ probe
            w_local = pattern.T @ probe[row_start:row_end]
        else:
            u_local = xp.empty(0, dtype=xp.float64)
            w_local = xp.zeros(n, dtype=xp.float64)
        w_global = xp.empty_like(w_local)
        comm.all_reduce(xp.ascontiguousarray(w_local), w_global, op="sum")
        local_asym = xp.array(
            [
                (
                    0
                    if (
                        row_end == row_start
                        or bool(
                            xp.allclose(
                                u_local,
                                w_global[row_start:row_end],
                                atol=1e-10,
                                rtol=1e-10,
                            )
                        )
                    )
                    else 1
                )
            ],
            dtype=xp.int32,
        )
        global_asym = xp.empty_like(local_asym)
        comm.all_reduce(local_asym, global_asym, op="max")
        if int(global_asym[0]) > 0:
            report.warn(
                "graph-asymmetric",
                "the graph is not structurally symmetric; "
                "hop overlaps and neighbors assume that it is.",
            )

    # One pass: coupled domains, and edges that jump by more than half a cell.
    pairs = set()
    jumps = [False] * 3
    for local_rows, columns in _iter_edges(pattern):
        rows = local_rows + row_start if row_start else local_rows
        row_owner, column_owner = owner[rows], owner[columns]
        different = row_owner != column_owner
        if bool(different.any()):
            keys = xp.unique(
                row_owner[different].astype(xp.int64) * n_domains
                + column_owner[different]
            )
            pairs.update(int(key) for key in get_host(keys))
        for axis in range(3):
            if not jumps[axis]:
                jump = abs(fractional[rows, axis] - fractional[columns, axis])
                jumps[axis] = bool((jump > 0.5).any())

    if is_distributed:
        assert comm is not None
        local_jumps = xp.asarray([int(j) for j in jumps], dtype=xp.int32)
        global_jumps = xp.empty_like(local_jumps)
        comm.all_reduce(local_jumps, global_jumps, op="max")
        jumps = [bool(int(v)) for v in get_host(global_jumps)]

        local_keys = xp.asarray(sorted(pairs), dtype=xp.int64)
        local_len = xp.array([local_keys.size], dtype=xp.int64)
        max_len = xp.empty_like(local_len)
        comm.all_reduce(local_len, max_len, op="max")
        if int(max_len[0]) > 0:
            all_keys = comm.all_gather_v(local_keys, axis=0)
            pairs = set(int(key) for key in get_host(xp.unique(all_keys)))
        else:
            pairs = set()

    for axis in range(3):
        if partition.partitions[axis] == 1:
            continue
        if partition.periodic[axis] and not jumps[axis]:
            report.warn(
                "periodic-no-coupling",
                f"axis {axis} is periodic, but the graph has no coupling across "
                "the periodic boundary.",
            )
        if not partition.periodic[axis] and jumps[axis]:
            report.warn(
                "periodic-missing",
                f"the graph couples orbitals more than half a cell apart along "
                f"axis {axis}, which is not periodic. Is the periodic flag missing?",
            )

    neighbors = {k: set() for k in range(n_domains)}
    for key in sorted(pairs):
        i, j = divmod(key, n_domains)
        neighbors[i].add(j)
        if i > j:
            continue
        grid_i, grid_j = partition.grid_index(i), partition.grid_index(j)
        for axis in range(3):
            distance = abs(grid_i[axis] - grid_j[axis])
            if partition.periodic[axis]:
                distance = min(distance, partition.partitions[axis] - distance)
            if distance > 1:
                report.warn(
                    "non-adjacent-coupling",
                    f"domains {i} and {j} are coupled but not adjacent along axis "
                    f"{axis} (domains thinner than the coupling range).",
                )
                break
    report.stats["neighbors"] = {k: sorted(v) for k, v in neighbors.items()}

    # Couplings of core rows that leave the extended set.
    heights = 1 / np.linalg.norm(np.linalg.inv(lattice_vectors), axis=0)
    dropped, needed = [], 0.0
    for k, ext in enumerate(overlapping.indices):
        core = partition.core_indices[k]
        if is_distributed:
            local_core = core[(core >= row_start) & (core < row_end)] - row_start
        else:
            local_core = core
        if local_core.size == 0:
            dropped.append(0)
            continue
        in_ext = xp.zeros(n, dtype=bool)
        in_ext[ext] = True
        columns = pattern[local_core].indices
        outside = columns[~in_ext[columns]]
        dropped.append(int(outside.size))
        if outside.size:
            distance = _distance_to_core(
                fractional,
                partition.grid_index(k),
                partition.partitions,
                partition.periodic,
                heights,
                cuts=partition.cuts,
            )
            needed = max(needed, float(distance[outside].max()))

    if is_distributed:
        assert comm is not None
        local_dropped = xp.asarray(dropped, dtype=xp.int64)
        global_dropped = xp.empty_like(local_dropped)
        comm.all_reduce(local_dropped, global_dropped, op="sum")
        dropped = [int(v) for v in get_host(global_dropped)]

        local_needed = xp.array([needed], dtype=xp.float64)
        global_needed = xp.empty_like(local_needed)
        comm.all_reduce(local_needed, global_needed, op="max")
        needed = float(global_needed[0])

    report.stats["dropped_couplings"] = dropped
    report.stats["dropped_reach"] = needed

    has_overlap = (overlapping.overlap_distance or 0) > 0 or (
        overlapping.overlap_hops or 0
    ) > 0
    if has_overlap and sum(dropped) > 0:
        report.warn(
            "dropped-couplings",
            f"the overlap is smaller than the coupling range: {sum(dropped)} couplings "
            f"from core rows leave their extended set (per domain: {dropped}). The "
            f"farthest one is {needed:.3g} Å from its core.",
        )


def _check_contacts(
    report: VerificationReport,
    overlapping: OverlappingPartition,
    contacts: ContactOrbitals,
    fractional: NDArray,
    lattice_vectors: np.ndarray,
) -> None:
    """Checks the contacts against the partitioning.

    A domain that owns no orbital of a contact must not have orbitals of
    that contact in its overlap: its CAP would reach into the contact.
    Overlap inside a contact that the domain owns (e.g. in transverse
    direction) is fine.

    Parameters
    ----------
    report : VerificationReport
        The report to add the findings to.
    overlapping : OverlappingPartition
        The partition with overlap.
    contacts : ContactOrbitals
        The orbitals of the contacts.
    fractional : NDArray
        Fractional orbital coordinates (wrapped along periodic axes)
        with shape: (n_orbitals, 3)
    lattice_vectors : np.ndarray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.

    """
    partition = overlapping.core
    n = int(partition.owner.size)
    heights = 1 / np.linalg.norm(np.linalg.inv(lattice_vectors), axis=0)

    membership = xp.zeros(n, dtype=xp.int32)
    masks, owners = [], []
    for c, (contact, indices) in enumerate(zip(contacts.contacts, contacts.indices)):
        label = _label(c, contact.name)
        mask = xp.zeros(n, dtype=bool)
        mask[indices] = True
        masks.append(mask)

        if indices.size == 0:
            report.warn("contact-empty", f"{label} contains no orbitals.")
            owners.append(set())
            continue

        membership[indices] += 1
        owning = sorted(int(k) for k in get_host(xp.unique(partition.owner[indices])))
        owners.append(set(owning))
        if len(owning) > 1:
            grid = np.array([partition.grid_index(k) for k in owning])
            axes = [a for a in range(3) if np.ptp(grid[:, a]) > 0]
            report.warn(
                "contact-split",
                f"{label} is split across domains {owning} (cut along axes {axes}).",
            )

    n_shared = int((membership > 1).sum())
    if n_shared:
        report.warn(
            "contact-overlap", f"{n_shared} orbitals belong to several contacts."
        )

    clearance = [np.inf] * contacts.n_contacts
    for k, ext in enumerate(overlapping.indices):
        overlap = ext[overlapping.n_core(k) :]
        distance = None
        for c, indices in enumerate(contacts.indices):
            if not owners[c] or k in owners[c]:
                continue
            if distance is None:
                distance = _distance_to_core(
                    fractional,
                    partition.grid_index(k),
                    partition.partitions,
                    partition.periodic,
                    heights,
                    cuts=partition.cuts,
                )
            closest = float(distance[indices].min())
            clearance[c] = min(clearance[c], closest)

            n_inside = int(masks[c][overlap].sum())
            if n_inside:
                report.warn(
                    "contact-foreign-overlap",
                    f"the overlap of domain {k} {partition.grid_index(k)} contains "
                    f"{n_inside} orbitals of {_label(c, contacts.contacts[c].name)}, "
                    f"which it does not own (closest {closest:.3g} Å from its core, "
                    f"overlap reaches {float(overlapping.distances[k].max()):.3g} Å). "
                    "Its CAP would reach into the contact; the domain is probably too "
                    "short along the transport direction.",
                )

    report.stats["contacts"] = [
        {
            "name": contact.name,
            "n_orbitals": int(indices.size),
            "owners": sorted(owners[c]),
            "clearance": clearance[c],
        }
        for c, (contact, indices) in enumerate(zip(contacts.contacts, contacts.indices))
    ]


@profiler.profile(label="Partitioning: verify_partition", level="default")
def verify_partition(
    overlapping: OverlappingPartition,
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    graph=None,
    contacts: ContactOrbitals | None = None,
    *,
    max_imbalance: float = 2.0,
    atol: float = 1e-10,
    emit_warnings: bool = True,
    raise_on_error: bool = True,
    comm: _SubCommunicator | None = None,
) -> VerificationReport:
    """Verifies a partitioning at runtime.

    The core and overlap checks always run. The graph checks need
    `graph`, and the contact checks need `contacts`. The graph and
    contact checks are skipped if the partitioning itself is broken.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The partition with overlap to verify.
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    graph : sparse matrix or DCSX, optional
        Matrix of shape ``(n_orbitals, n_orbitals)`` in serial mode, or
        row-distributed ``(n_local, n_orbitals)`` when ``comm`` is
        provided with ``comm.size > 1``. Must be a full matrix
        (``symmetry=None`` for ``DCSX``).
    contacts : ContactOrbitals, optional
        The orbitals of the contacts.
    max_imbalance : float, optional
        Largest allowed ratio of the biggest core to the mean core size.
    atol : float, optional
        Absolute tolerance for the partition of unity and distances.
    emit_warnings : bool, optional
        Whether to emit every warning with `warnings.warn` (rank 0 only
        in distributed mode).
    raise_on_error : bool, optional
        Whether to raise a `PartitionError` if an error was found.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed ``graph``. Default is
        ``None`` (serial).

    Returns
    -------
    VerificationReport

    """
    partition = overlapping.core
    n = int(partition.owner.size)
    is_distributed = comm is not None and comm.size > 1

    coords = xp.asarray(orbital_coordinates)
    if coords.shape != (n, 3):
        raise ValueError("orbital_coordinates must have shape (n_orbitals, 3).")

    row_offsets = None
    if graph is not None:
        if is_distributed:
            assert comm is not None
            row_counts = _gather_row_counts(graph.shape[0], comm)
            n_global = int(np.sum(row_counts))
            if n_global != n or graph.shape[1] != n:
                raise ValueError(
                    f"Distributed graph must have global shape {(n, n)}, "
                    f"got local shape {graph.shape} with total rows {n_global}."
                )
            row_offsets = np.cumsum(np.concatenate(([0], row_counts)))
        else:
            if graph.shape != (n, n):
                raise ValueError("graph must have shape (n_orbitals, n_orbitals).")
    lattice = np.asarray(lattice_vectors)

    report = VerificationReport()
    _check_core(report, partition, max_imbalance)
    if report.ok:
        _check_overlap(report, overlapping, atol)

    if report.ok and (graph is not None or contacts is not None):
        fractional = fractional_coordinates(
            coords, lattice, partition.origin, partition.periodic
        )
        if graph is not None:
            _check_graph(
                report,
                overlapping,
                graph,
                fractional,
                lattice,
                comm=comm if is_distributed else None,
                row_offsets=row_offsets,
            )
        if contacts is not None:
            _check_contacts(report, overlapping, contacts, fractional, lattice)

    if emit_warnings and (not is_distributed or comm.rank == 0):
        for issue in report.warnings:
            warnings.warn(f"[{issue.code}] {issue.message}", stacklevel=2)
    if raise_on_error and report.errors:
        raise PartitionError(report.summary())
    return report
