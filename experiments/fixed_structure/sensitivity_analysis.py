"""
Truncation Parameter (T) Sensitivity Analysis Experiments (DPM-SPBN)
====================================================================

This script evaluates how the truncation parameter `T` (`n_components`, i.e., the
maximum number of mixture components) affects density estimation accuracy and
computational performance in Dirichlet Process Mixture Semiparametric Bayesian
Networks (DPM-SPBN).

Experiments are conducted on the fixed 15-node ground-truth Bayesian Network DAG
under two distributional complexity regimes:
- `rough`: Semiparametric ground-truth distribution combining Linear Gaussian CPDs
  and complex non-Gaussian CPDs (`CDPMType`).
- `nonparametric`: Fully nonparametric ground-truth distribution where every node
  is modeled with a Conditional Dirichlet Process Mixture (`CDPMType`).

Experimental Setup & Hyperparameters:
-------------------------------------
- Network structure: Fixed 15-node ground-truth DAG.
- Distributional complexity (`DENSITY_LEVELS`): `rough` and `nonparametric`.
- Truncation parameter grid (`N_COMPONENTS_GRID`, parameter `T`):
  `[10, 20, 30, 40, 50]` mixture components.
- Sample sizes: Training sets of `N` in `[200, 2000, 10000, 50000, 100000]`,
  evaluated against independent validation sets of `10000` samples across `50`
  iterations per configuration.

Evaluated Models:
-----------------
For each value of `T` in `N_COMPONENTS_GRID`, we evaluate the structured DPM
Semiparametric Bayesian Network (`DPMSemiparametricBN`) using two variational
inference algorithms for `CDPMType` nodes:
- `CAVI`: Coordinate Ascent Variational Inference.
- `GPCAVI`: Generalized Prior CAVI variant.

Usage:
------
    python sensitivity_analysis.py
"""

import gc
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import pybnesian as pb

# Ensure the parent directory is on the module search path so the unified
# `densities.py` module can be imported regardless of the working directory.
PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

# Import ground-truth sampling and log-density evaluation functions from the
# unified repository module.
from densities import (
    sampling_fifteen_rough,
    log_density_fifteen_rough,
    sampling_fifteen_nonparametric,
    log_density_fifteen_nonparametric,
)

# Suppress deprecation warnings for cleaner experiment logs.
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ==============================================================================
# 1. FIXED 15-NODE BAYESIAN NETWORK STRUCTURE & GROUND-TRUTH MAPPING
# ==============================================================================

NODES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O']

ARCS = [
    ('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'),
    ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'), ('F', 'L'), ('G', 'L'),
    ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'),
    ('K', 'M'), ('K', 'L'), ('M', 'L'), ('N', 'M'), ('O', 'M'),
]

# Semiparametric (`rough`) node types: Linear Gaussian for linear-Gaussian nodes
# (A, C, J, N) and Conditional DPM (CDPM) for all remaining nodes.
ROUGH_NODE_TYPES = [
    ('A', pb.LinearGaussianCPDType()), ('B', pb.CDPMType()),
    ('C', pb.LinearGaussianCPDType()), ('D', pb.CDPMType()),
    ('E', pb.CDPMType()),              ('F', pb.CDPMType()),
    ('G', pb.CDPMType()),              ('H', pb.CDPMType()),
    ('I', pb.CDPMType()),              ('J', pb.LinearGaussianCPDType()),
    ('K', pb.CDPMType()),              ('L', pb.CDPMType()),
    ('M', pb.CDPMType()),              ('N', pb.LinearGaussianCPDType()),
    ('O', pb.CDPMType()),
]

# Nonparametric node types: all 15 nodes are modeled with CDPM.
NONPARAMETRIC_NODE_TYPES = [(node, pb.CDPMType()) for node in NODES]

# Maps each density level to its sampling function, exact log-density evaluator,
# and corresponding Bayesian Network node-type specification.
DENSITIES = {
    'rough': {
        'sampling': sampling_fifteen_rough,
        'log_density': log_density_fifteen_rough,
        'node_types': ROUGH_NODE_TYPES,
    },
    'nonparametric': {
        'sampling': sampling_fifteen_nonparametric,
        'log_density': log_density_fifteen_nonparametric,
        'node_types': NONPARAMETRIC_NODE_TYPES,
    },
}


# ==============================================================================
# 2. EXPERIMENT HYPERPARAMETERS
# ==============================================================================

# -- Global Experiment Hyperparameters --
DENSITY_LEVELS = ['rough', 'nonparametric']          # Ground-truth densities to evaluate.
TRAINING_SIZES = [200, 2000, 10000, 50000, 100000]   # Training dataset sizes (N).
VALIDATION_SIZE = 10000                              # Independent validation set size.
ITERATIONS = 50                                      # Monte Carlo trials per configuration.

# -- Sensitivity Parameter Grid --
# Truncation parameter T: maximum number of mixture components for CAVI / GPCAVI.
N_COMPONENTS_GRID = [10, 20, 30, 40, 50]

# Output directory for incrementally saved CSV results.
OUTPUT_DIR = 'results/sensitivity_analysis'


# ==============================================================================
# 3. MODEL EVALUATION HELPER
# ==============================================================================

def evaluate_spbn_dpm(base_model, cdpm_nodes, inference_method, train_df, val_df, true_slogl):
    """
    Fit and evaluate a structured DPM Semiparametric Bayesian Network (DPM-SPBN).

    Args:
        base_model (pb.DPMSemiparametricBN): Unfitted template BN to clone.
        cdpm_nodes (list[str]): Node names configured with `pb.CDPMType`.
        inference_method: PyBNesian variational inference method (e.g., CAVI, GPCAVI).
        train_df (pd.DataFrame): Training dataset.
        val_df (pd.DataFrame): Independent validation dataset.
        true_slogl (float): Ground-truth summed log-likelihood on `val_df`.

    Returns:
        tuple[float, float, float]:
            - Training time in seconds.
            - Validation scoring time in microseconds.
            - Absolute summed log-likelihood error `|slogl - true_slogl|`.
    """
    model = base_model.clone()
    fit_args = pb.Arguments({
        node: pb.Kwargs(inference_method=inference_method) for node in cdpm_nodes
    })

    t0 = time.time()
    model.fit(train_df, fit_args)
    train_time = time.time() - t0

    t0 = time.time()
    pred_slogl = float(model.slogl(val_df))
    pred_time_us = (time.time() - t0) * 1e6

    slogl_err = abs(pred_slogl - true_slogl)

    del model
    return train_time, pred_time_us, slogl_err


# ==============================================================================
# 4. EXPERIMENT EXECUTION LOOP
# ==============================================================================

def run_experiments():
    """Execute the 15-node DPM-SPBN truncation parameter (T) sensitivity analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"{'=' * 80}")
    print(f"Running 15-Node DPM-SPBN Sensitivity Analysis | T (n_components) = {N_COMPONENTS_GRID}")
    print(f"{'=' * 80}")

    for density_level in DENSITY_LEVELS:
        cfg = DENSITIES[density_level]
        sampling_func = cfg['sampling']
        log_density_func = cfg['log_density']
        node_types = cfg['node_types']

        # Build the unfitted structured DPM-SPBN template for this density level.
        base_spbn_dpm = pb.DPMSemiparametricBN(NODES, arcs=ARCS, node_types=node_types)
        cdpm_nodes = [node for node, cpd_type in node_types if isinstance(cpd_type, pb.CDPMType)]

        print(f"\n{'=' * 80}")
        print(f"Density Level: {density_level} (CDPM nodes: {len(cdpm_nodes)}/{len(NODES)})")
        print(f"{'=' * 80}")

        for train_size in TRAINING_SIZES:
            print(f"\n--- Training size: {train_size} ---")
            results = []
            results_csv = os.path.join(
                OUTPUT_DIR,
                f"15nodes_sensitivity_analysis_{density_level}_{train_size}.csv",
            )

            for iteration in range(ITERATIONS):
                print(f"  Iteration {iteration + 1}/{ITERATIONS}")

                # --- 4A. DATA GENERATION & GROUND-TRUTH EVALUATION ---
                training_sample = sampling_func(seed=iteration, N=train_size)
                validation_sample = sampling_func(seed=1000 + iteration, N=VALIDATION_SIZE)

                true_logdens_vec = validation_sample.apply(log_density_func, axis=1).values
                true_slogl = float(np.sum(true_logdens_vec))

                # --- 4B. SWEEP OVER TRUNCATION PARAMETER T (n_components) ---
                for n_comp in N_COMPONENTS_GRID:
                    row = {
                        'iteration': iteration,
                        'structure_size': len(NODES),
                        'density_level': density_level,
                        'training_size': train_size,
                        'validation_size': VALIDATION_SIZE,
                        'n_components': n_comp,
                    }

                    # Variational inference methods parameterized by truncation level T.
                    methods = [
                        ('CAVI', pb.CAVI(n_components=n_comp)),
                        ('GPCAVI', pb.GPCAVI(n_components=n_comp)),
                    ]

                    for prefix, method in methods:
                        tr_t, val_us, err = evaluate_spbn_dpm(
                            base_spbn_dpm,
                            cdpm_nodes,
                            method,
                            training_sample,
                            validation_sample,
                            true_slogl,
                        )
                        row[f'SPBN_{prefix}_train_time'] = round(tr_t, 4)
                        row[f'SPBN_{prefix}_time_us'] = round(val_us, 2)
                        row[f'SPBN_{prefix}_slogl_err'] = round(err, 4)

                    results.append(row)

                # Release datasets and C++ backend allocations after each iteration.
                del training_sample, validation_sample
                gc.collect()

                # Export incrementally after each iteration to safeguard long runs.
                pd.DataFrame(results).to_csv(results_csv, index=False)

            print(f"  ✓ Results saved -> {results_csv}")

    print("\nALL 15-NODE DPM-SPBN SENSITIVITY ANALYSIS EXPERIMENTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_experiments()