"""interaudit: Calibrated interaction testing and false-positive auditing for pharmacogenomics."""

from .core import (
    deterministic_seed,
    rank_int,
    factorize_codes,
    collapse_rare_lineages,
    center_within,
    rcs_basis,
    orthonormal_basis,
    project_out,
    select_z_neighbor_rcs,
    screen_threshold_features,
    ols_fit,
    OLSResult,
)
from .perm import (
    wild_bootstrap_webb6,
    WildBootResult,
    build_variance_strata,
    stratified_fl_perm,
    PermResult,
)
from .kernel import quadratic_kernel_test, build_augmented_null, pc_quadratic_features, KernelResult
from .audit import run_ablation_ladder, scan_pairs_with_pruning, AblationReport
from .power import (
    power_partial_r,
    min_detectable_r,
    apriori_power_binary,
    mde_from_cell_counts,
    min_detectable_binary_delta,
    build_power_atlas,
)

__all__ = [
    "deterministic_seed",
    "rank_int",
    "factorize_codes",
    "collapse_rare_lineages",
    "center_within",
    "rcs_basis",
    "orthonormal_basis",
    "project_out",
    "select_z_neighbor_rcs",
    "screen_threshold_features",
    "ols_fit",
    "OLSResult",
    "wild_bootstrap_webb6",
    "WildBootResult",
    "build_variance_strata",
    "stratified_fl_perm",
    "PermResult",
    "quadratic_kernel_test",
    "build_augmented_null",
    "pc_quadratic_features",
    "KernelResult",
    "run_ablation_ladder",
    "scan_pairs_with_pruning",
    "AblationReport",
    "power_partial_r",
    "min_detectable_r",
    "apriori_power_binary",
    "mde_from_cell_counts",
    "min_detectable_binary_delta",
    "build_power_atlas",
]
__version__ = "1.0.0"
