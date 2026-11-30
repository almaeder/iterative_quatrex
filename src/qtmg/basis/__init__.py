# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Hk-GenEO coarse basis construction and coarse-space preconditioner."""

from qtmg.basis.basis import (
    BasisBuilder,
    CoarseBasis,
    LocalSpectrum,
    assemble_basis,
    build_basis,
    solve_local_eigenproblems,
)
from qtmg.basis.coarse_solve import CoarsePreconditioner
from qtmg.basis.eigen_problem import HamiltonianOverlapProblem, LocalEigenproblem
from qtmg.basis.eigen_solver import (
    DenseGeneralEigenSolver,
    DenseHermitianEigenSolver,
    LocalEigenSolver,
    ShiftInvertEigenSolver,
)
from qtmg.basis.mode_selector import (
    AllModesSelector,
    ModeSelector,
    NearestModesSelector,
    SmallestModesSelector,
    WindowSelector,
)

__all__ = [
    "AllModesSelector",
    "BasisBuilder",
    "CoarseBasis",
    "CoarsePreconditioner",
    "DenseGeneralEigenSolver",
    "DenseHermitianEigenSolver",
    "HamiltonianOverlapProblem",
    "LocalEigenSolver",
    "LocalEigenproblem",
    "LocalSpectrum",
    "ModeSelector",
    "NearestModesSelector",
    "ShiftInvertEigenSolver",
    "SmallestModesSelector",
    "WindowSelector",
    "assemble_basis",
    "build_basis",
    "solve_local_eigenproblems",
]
