# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

import warnings
from pathlib import Path

import numpy as np

from qttools import NDArray, sparse, xp
from quatrex.core.config import parse_config
from quatrex.device import create_device


def _get_obc_result_info(obc_results):

    num_injected = np.zeros(len(obc_results), dtype=np.int32)
    num_reflected = np.zeros(len(obc_results), dtype=np.int32)
    for i, obc_result in enumerate(obc_results.values()):
        num_injected[i] = obc_result.injection[0].shape[1]
        if obc_result.reflection is not None:
            num_reflected[i] = obc_result.reflection[0].shape[1]

    return num_injected, num_reflected


def _assemble_rhs(obc_results, num_orbitals) -> NDArray:

    num_injected, num_reflected = _get_obc_result_info(obc_results)

    total_num_injected = num_injected.sum()
    print("Total number of injected modes:", total_num_injected)

    if total_num_injected == 0:
        # This means we will be skipping the energy point.
        return xp.zeros((num_orbitals, 0), dtype=xp.complex128, order="F")

    rhs = xp.zeros(
        (num_orbitals, total_num_injected),
        dtype=xp.complex128,
        order="F",
    )

    offsets_injected = np.hstack((0, np.cumsum(num_injected)))

    # Add the injection vector in the contact elements of the rhs
    for i, (contact, obc_result) in enumerate(obc_results.items()):
        rhs[contact.orbital_indices, offsets_injected[i] : offsets_injected[i + 1]] = (
            obc_result.injection[0]
        )

    rhs = xp.asfortranarray(rhs)

    return rhs


def generate_inputs(
    config: Path,
    energies: float | list[float],
) -> tuple:
    """Generate the inputs for the system solve in the QTBM model.

    Parameters
    ----------
    config : Path
        Path to the configuration file for quatrex.
    energies : float | list[float]
        Energies at which to generate the inputs. Can be a single float or a list of floats.

    Returns
    -------
    tuple
        A tuple containing the following elements:
        - h : sparse matrix
            The Hamiltonian matrix.
        - s : sparse matrix
            The overlap matrix.
        - bare_systems : list of sparse matrices
            The bare system matrices for each energy.
        - sigmas : list of lists of sparse matrices
            The self-energy matrices for each contact and energy.
        - full_systems : list of sparse matrices
            The full system matrices for each energy.
        - rhs_list : list of NDArray
            The right-hand side vectors for each energy.

    """

    if not isinstance(energies, list):
        energies = [energies]

    config = parse_config(config)
    # setup_context(config)

    if config.qtbm.low_rank_obc:
        # Low rank means here that the rank is even lower than the
        # contact size since we ignore certain incoming modes.
        raise ValueError("Low rank obc is not supported in this simple test script")

    device = create_device(config)

    for contact in device.contacts:
        ny, nz = contact.transverse_repetition_grid
        if contact.transport_repetitions != 1:
            raise ValueError(
                "This simple test script only supports contacts with "
                "transport repetition of 1.\n"
                f"The contact {contact.name} has transport repetition of {contact.transport_repetitions}"
            )

        if ny != 1 or nz != 1:
            raise ValueError(
                "This simple test script only supports contacts with "
                "transverse repetition grid of (1, 1).\n"
                f"The contact {contact.name} has transverse repetition grid of ({ny}, {nz})"
            )

    # produce gamma hamiltonian
    h = None
    for r, h_r in device.hamiltonians.items():
        if h is None:
            h = h_r
        else:
            h += h_r
    h = h + h.conj().T - sparse.diags(h.diagonal())

    s = None
    for r, s_r in device.overlap_matrices.items():
        if s is None:
            s = s_r
        else:
            s += s_r
    s = s + s.conj().T - sparse.diags(s.diagonal())

    bare_systems = []
    rhs_list = []
    sigmas = []
    full_systems = []
    for energy in energies:

        bare_system = (
            energy * s
            - h
            - 0.5
            * (
                s.multiply(device.potential[:, xp.newaxis])
                + s.multiply(device.potential[xp.newaxis, :])
            )
        )

        obc_results = {}
        for contact in device.contacts:
            obc_results[contact] = contact.compute_boundary(
                bare_system,
                False,
                [0.0, 0.0, 0.0],
                return_modes_only=False,
            )

        rhs = _assemble_rhs(obc_results, bare_system.shape[0])

        if rhs.size == 0:
            warnings.warn(
                f"Skipping energy {energy} eV since no modes are injected from the contacts."
            )
            bare_systems.append(None)
            rhs_list.append(None)
            sigmas.append(None)
            full_systems.append(None)
            continue

        bare_systems.append(bare_system)
        rhs_list.append(rhs)

        full_system = bare_system.copy()

        sig = []
        for contact, obc_result in obc_results.items():
            for k_t, sigma_obc in obc_result.sigma_obc_k.items():
                sig.append(sigma_obc[0, :, :])
                # full_system[contact.orbital_indices, :][:, contact.orbital_indices] -= sigma_obc[0, :, :]
                idx = contact.orbital_indices
                full_system[np.ix_(idx, idx)] -= sigma_obc[0, :, :]

        full_systems.append(full_system)

        if len(sig) != 2:
            raise ValueError("This simple test script only supports two contacts.")

        sigmas.append(sig)

    return h, s, bare_systems, sigmas, full_systems, rhs_list, device


def generate_device(
    config: Path,
) -> tuple:

    config = parse_config(config)
    # setup_context(config)

    if config.qtbm.low_rank_obc:
        # Low rank means here that the rank is even lower than the
        # contact size since we ignore certain incoming modes.
        raise ValueError("Low rank obc is not supported in this simple test script")

    device = create_device(config)

    for contact in device.contacts:
        ny, nz = contact.transverse_repetition_grid
        if contact.transport_repetitions != 1:
            raise ValueError(
                "This simple test script only supports contacts with "
                "transport repetition of 1.\n"
                f"The contact {contact.name} has transport repetition of {contact.transport_repetitions}"
            )

        if ny != 1 or nz != 1:
            raise ValueError(
                "This simple test script only supports contacts with "
                "transverse repetition grid of (1, 1).\n"
                f"The contact {contact.name} has transverse repetition grid of ({ny}, {nz})"
            )

    # produce gamma hamiltonian
    h = None
    for r, h_r in device.hamiltonians.items():
        if h is None:
            h = h_r
        else:
            h += h_r
    h = h + h.conj().T - sparse.diags(h.diagonal())

    s = None
    for r, s_r in device.overlap_matrices.items():
        if s is None:
            s = s_r
        else:
            s += s_r
    s = s + s.conj().T - sparse.diags(s.diagonal())

    return h, s, device


def generate_system(
    device,
    h,
    s,
    energies: float | list[float],
) -> tuple:

    if not isinstance(energies, list):
        energies = [energies]

    bare_systems = []
    rhs_list = []
    sigmas = []
    full_systems = []
    for energy in energies:

        bare_system = (
            energy * s
            - h
            - 0.5
            * (
                s.multiply(device.potential[:, xp.newaxis])
                + s.multiply(device.potential[xp.newaxis, :])
            )
        )

        obc_results = {}
        for contact in device.contacts:
            obc_results[contact] = contact.compute_boundary(
                bare_system,
                False,
                [0.0, 0.0, 0.0],
                return_modes_only=False,
            )

        rhs = _assemble_rhs(obc_results, bare_system.shape[0])

        if rhs.size == 0:
            warnings.warn(
                f"Skipping energy {energy} eV since no modes are injected from the contacts."
            )
            bare_systems.append(None)
            rhs_list.append(None)
            sigmas.append(None)
            full_systems.append(None)
            continue

        bare_systems.append(bare_system)
        rhs_list.append(rhs)

        full_system = bare_system.copy()

        sig = []
        for contact, obc_result in obc_results.items():
            for k_t, sigma_obc in obc_result.sigma_obc_k.items():
                sig.append(sigma_obc[0, :, :])
                # full_system[contact.orbital_indices, :][:, contact.orbital_indices] -= sigma_obc[0, :, :]
                idx = contact.orbital_indices
                full_system[np.ix_(idx, idx)] -= sigma_obc[0, :, :]

        full_systems.append(full_system)

        if len(sig) != 2:
            raise ValueError("This simple test script only supports two contacts.")

        sigmas.append(sig)

    return bare_systems, sigmas, full_systems, rhs_list
