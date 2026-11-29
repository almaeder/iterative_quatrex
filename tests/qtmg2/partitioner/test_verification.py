# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Real-device sanity tests for the partition verification step."""

import numpy as np
import pytest

from qtmg2.partitioning.contact import Contact, ContactOrbitals, find_contact_orbitals
from qtmg2.partitioning.overlap_addition import add_overlap
from qtmg2.partitioning.verification import verify_partition
from tests.qtmg2.conftest import DeviceSetup


def _build_contacts(s: DeviceSetup) -> ContactOrbitals | None:
    """Convert real-space quatrex contacts into `ContactOrbitals`."""
    device = s.device
    if not device.contacts:
        return None

    real_space_contacts = []
    for contact in device.contacts:
        if contact.contact_config._contact_finder_method == "from_unit":
            pytest.skip("Device created from unit, skipping verification test.")

        lattice_vectors = np.asarray(
            contact.contact_config.lattice_vectors, dtype=float
        )
        origin = np.asarray(contact.contact_config.origin, dtype=float)

        rep = list(contact.transverse_repetition_grid)
        rep.insert(contact.transport_direction, contact.transport_repetitions)

        off = list(contact.origin_key[1:])
        off.insert(contact.transport_direction, 0)

        box_origin = origin - np.asarray(off, dtype=float) @ lattice_vectors
        vectors = lattice_vectors * np.asarray(rep, dtype=float)[:, None]
        real_space_contacts.append(Contact(box_origin, vectors, name=contact.name))

    return find_contact_orbitals(s.coords, real_space_contacts)


@pytest.mark.mpi_skip()
def test_verification_hops(device_setup: DeviceSetup, hops_graph, overlap_hops: int):
    """Verify hop-based overlapping partitions on real devices."""
    s = device_setup
    contacts = _build_contacts(s)
    op = add_overlap(
        s.partition, s.coords, s.lattice, overlap_hops=overlap_hops, graph=hops_graph
    )

    report = verify_partition(
        op,
        s.coords,
        s.lattice,
        graph=hops_graph,
        contacts=contacts,
        emit_warnings=False,
    )

    assert report.ok
    assert report.errors == []
    assert sum(report.stats["n_core"]) == s.n_orbitals
    assert report.stats["n_overlap"] == [
        len(op.indices[k]) - op.n_core(k) for k in range(op.n_domains)
    ]
    assert report.stats["dropped_couplings"] == [0] * op.n_domains
    assert report.stats["dropped_reach"] == 0.0

    if contacts is not None:
        assert len(report.stats["contacts"]) == contacts.n_contacts
        for entry in report.stats["contacts"]:
            assert entry["n_orbitals"] > 0


@pytest.mark.mpi_skip()
def test_verification_distance(device_setup: DeviceSetup, overlap_distance: float):
    """Verify distance-based overlapping partitions on real devices."""
    s = device_setup
    contacts = _build_contacts(s)
    op = add_overlap(
        s.partition, s.coords, s.lattice, overlap_distance=overlap_distance
    )

    report = verify_partition(
        op,
        s.coords,
        s.lattice,
        contacts=contacts,
        emit_warnings=False,
    )

    assert report.ok
    assert report.errors == []
    assert sum(report.stats["n_core"]) == s.n_orbitals
    assert all(r <= overlap_distance + 1e-8 for r in report.stats["overlap_reach"])

    if contacts is not None:
        assert len(report.stats["contacts"]) == contacts.n_contacts
