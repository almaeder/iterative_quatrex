# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Woodbury formula and low-rank operator abstractions for ``qtmg``."""

from qtmg.woodbury.low_rank import (
    LowRankBlock,
    LowRankOperator,
    LowRankUpdate,
    real_aware_spmm,
)
from qtmg.woodbury.solver import WoodburySolver, real_aware_solve

__all__ = [
    "LowRankBlock",
    "LowRankOperator",
    "LowRankUpdate",
    "WoodburySolver",
    "real_aware_solve",
    "real_aware_spmm",
]
