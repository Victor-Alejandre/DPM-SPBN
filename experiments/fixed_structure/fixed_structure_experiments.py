"""
Fixed-Structure Bayesian Network CPD Learning Experiments
=========================================================

This script executes a series of experiments to evaluate and compare different
Conditional Probability Distribution (CPD) learning methods within Bayesian Networks.
The underlying Directed Acyclic Graph (DAG) structure is fixed and provided to the
models a priori. The primary objective is to assess the efficacy of various CPD
learning algorithms in approximating the true underlying distributions across
different network sizes, sample sizes, and distributional complexities.

Experimental Setup & Hyperparameters:
-------------------------------------
- Network sizes (`structure_sizes`): 5, 10, and 15 nodes with fixed ground-truth DAGs.
- Distributional complexity (`density_levels`): `smooth`, `medium`, `rough`, and
  `nonparametric` (all nodes modeled as nonparametric CPD types).
- Sample sizes: training sets of `N` in `[200, 2000, 10000, 50000]`, evaluated against
  independent validation sets of `10000` samples across `50` iterations per configuration.
- Model hyperparameters: `n_components_val = 20` initial mixture components for CAVI,
  GPCAVI, and standalone unstructured GMM variants; `memoized_iters = 100`
  (`batch_size=1000` for N < 100k, `birth_freq=5`, `birth_max_iter=15`) for Memoized
  GPCAVI; `alpha = 0.05` for the local semiparametric copula variant (`LRSemiparametricBN`); 
  full-covariance unstructured `GMM` with `n_components = 20` (`max_iter=1000`, `reg_covar=1e-6`,
  retried up to `1e-0`).
"""

import os
import gc
import sys
import time
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import pybnesian as pb
from sklearn.mixture import GaussianMixture


# Ensure both script directory and parent directory are on sys.path.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
for path in (SCRIPT_DIR, PARENT_DIR):
    if path not in sys.path:
        sys.path.append(path)

# Import local variant models.
try:
    from auxiliary_models import GPCBN, SemiparametricBN as LRSemiparametricBN, GaussianCBN
except ImportError:
    print("Warning: 'auxiliary_models.py' not found. Please ensure it is present.")

# Import ground-truth sampling and density evaluation functions.
from densities import (
    sampling_five_smooth, log_density_five_smooth,
    sampling_five_medium, log_density_five_medium,
    sampling_five_rough, log_density_five_rough,
    sampling_five_nonparametric, log_density_five_nonparametric,

    sampling_ten_smooth, log_density_ten_smooth,
    sampling_ten_medium, log_density_ten_medium,
    sampling_ten_rough, log_density_ten_rough,
    sampling_ten_nonparametric, log_density_ten_nonparametric,

    sampling_fifteen_smooth, log_density_fifteen_smooth,
    sampling_fifteen_medium, log_density_fifteen_medium,
    sampling_fifteen_rough, log_density_fifteen_rough,
    sampling_fifteen_nonparametric, log_density_fifteen_nonparametric
)

warnings.filterwarnings("ignore", category=DeprecationWarning)


# ==============================================================================
# 1. FIXED BAYESIAN NETWORK STRUCTURES & GROUND-TRUTH MAPPING
# ==============================================================================

structures = {
    5: {
        'nodes': ['A', 'B', 'C', 'D', 'E'],
        'arcs': [('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
        'node_types': {
            'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.CKDEType(),
            'D': pb.LinearGaussianCPDType(), 'E': pb.CKDEType()
        }
    },
    10: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
        'arcs': [('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'),
                 ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'),
                 ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'),
                 ('H', 'G'), ('H', 'J'), ('I', 'J')],
        'node_types': {
            'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.CKDEType(),
            'D': pb.LinearGaussianCPDType(), 'E': pb.LinearGaussianCPDType(),
            'F': pb.CKDEType(), 'G': pb.CKDEType(), 'H': pb.CKDEType(),
            'I': pb.LinearGaussianCPDType(), 'J': pb.CKDEType()
        }
    },
    15: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
        'arcs': [('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'),
                 ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'),
                 ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'),
                 ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'),
                 ('M', 'L'), ('N', 'M'), ('O', 'M')],
        'node_types': {
            'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.LinearGaussianCPDType(),
            'D': pb.CKDEType(), 'E': pb.CKDEType(), 'F': pb.CKDEType(), 'G': pb.CKDEType(),
            'H': pb.CKDEType(), 'I': pb.CKDEType(), 'J': pb.LinearGaussianCPDType(),
            'K': pb.CKDEType(), 'L': pb.CKDEType(), 'M': pb.CKDEType(),
            'N': pb.LinearGaussianCPDType(), 'O': pb.CKDEType()
        }
    }
}

all_densities_map = {
    5: {
        'smooth': (sampling_five_smooth, log_density_five_smooth),
        'medium': (sampling_five_medium, log_density_five_medium),
        'rough': (sampling_five_rough, log_density_five_rough),
        'nonparametric': (sampling_five_nonparametric, log_density_five_nonparametric)
    },
    10: {
        'smooth': (sampling_ten_smooth, log_density_ten_smooth),
        'medium': (sampling_ten_medium, log_density_ten_medium),
        'rough': (sampling_ten_rough, log_density_ten_rough),
        'nonparametric': (sampling_ten_nonparametric, log_density_ten_nonparametric)
    },
    15: {
        'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth),
        'medium': (sampling_fifteen_medium, log_density_fifteen_medium),
        'rough': (sampling_fifteen_rough, log_density_fifteen_rough),
        'nonparametric': (sampling_fifteen_nonparametric, log_density_fifteen_nonparametric)
    }
}


# ==============================================================================
# 2. EXPERIMENT HYPERPARAMETERS & GMM RETRY HELPER
# ==============================================================================

structure_sizes = [5, 10, 15]
density_levels = ['smooth', 'medium', 'rough', 'nonparametric']
training_sizes = [200, 2000, 10000, 50000]
validation_sizes = [10000]
iterations = 50

n_components_val = 20
memoized_iters = 100

base_gmm_params = {
    'n_components': n_components_val,
    'covariance_type': 'full',
    'max_iter': 1000,
    'n_init': 1,
    'init_params': 'kmeans',
    'reg_covar': 1e-6,
    'tol': 1e-3,
}

output_dir = 'resultados_fixed_structure'
os.makedirs(output_dir, exist_ok=True)


def run_with_reg_covar_retry(
    run_fn,
    base_params: dict,
    method_label: str,
    context_label: str,
    min_exp: int = 0
):
    """
    Executes run_fn(params) starting from base_params['reg_covar'] (e.g., 1e-6).
    On failure (such as ill-conditioned covariance matrices), decreases the negative
    exponent by 1 (1e-6 -> 1e-5 -> 1e-4 -> ... down to 1e-min_exp) and relaunches.
    """
    start_exp = int(round(-np.log10(base_params['reg_covar'])))
    current_exp = start_exp

    while current_exp >= min_exp:
        attempt_params = base_params.copy()
        attempt_params['reg_covar'] = 10.0 ** (-current_exp)
        try:
            result = run_fn(attempt_params)
            if current_exp < start_exp:
                print(
                    f"      [REG_COVAR RETRY SUCCESS] {context_label} | {method_label} "
                    f"succeeded after stepping reg_covar from 1e-{start_exp} to 1e-{current_exp}."
                )
            return result
        except (ValueError, np.linalg.LinAlgError) as e:
            next_exp = current_exp - 1
            if next_exp < min_exp:
                print(
                    f"      [REG_COVAR ERROR] {context_label} | {method_label} failed even at "
                    f"reg_covar=1e-{current_exp} ({type(e).__name__}: {e}). No retries left."
                )
                raise
            print(
                f"      [REG_COVAR RETRY] {context_label} | {method_label} failed with "
                f"reg_covar=1e-{current_exp} ({type(e).__name__}: {e}). "
                f"Relaunching with reg_covar=1e-{next_exp}..."
            )
            current_exp = next_exp


# ==============================================================================
# 3. EXPERIMENT EXECUTION LOOP
# ==============================================================================

for structure_size in structure_sizes:
    print(f"\n{'='*80}")
    print(f"Running Fixed Structure Experiments | Nodes: {structure_size}")
    print(f"{'='*80}")

    nodes = structures[structure_size]['nodes']
    arcs = structures[structure_size]['arcs']

    # Initialize a fixed NetworkX DAG for the local models.
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    dag.add_edges_from(arcs)

    for train_size in training_sizes:
        print(f"\n--- Training size: {train_size} ---")
        results = []
        results_csv = os.path.join(output_dir, f"experiments_results_{structure_size}_{train_size}.csv")
        mem_batch_size = 10000 if train_size >= 100000 else 1000

        for density_level in density_levels:
            print(f"\n  [ Density level: {density_level} ]")

            # Use all-nonparametric node types for the fully nonparametric regime.
            if density_level == 'nonparametric':
                node_types = [(node, pb.CKDEType()) for node in nodes]
            else:
                node_types = [(node, structures[structure_size]['node_types'][node]) for node in nodes]

            base_spbn_kde = pb.SemiparametricBN(nodes, arcs=arcs, node_types=node_types)
            dpm_node_types = [
                (node, pb.CDPMType()) if isinstance(cpd, pb.CKDEType) else (node, cpd)
                for node, cpd in node_types
            ]
            base_spbn_dpm = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=dpm_node_types)

            sampling_func, log_density_func = all_densities_map[structure_size][density_level]

            for iteration in range(iterations):
                print(f"    Iteration {iteration + 1}/{iterations}")

                # --- 3A. TRAINING DATA GENERATION ---
                training_sample = sampling_func(seed=iteration, N=train_size)
                train_matrix = training_sample[nodes].values

                # --- 3B. MODEL TRAINING ---
                # 1. Local Models
                gpcbn = GPCBN(dag)
                t0 = time.time(); gpcbn.fit(training_sample); time_gpcbn_train = time.time() - t0

                gcbn = GaussianCBN(dag)
                t0 = time.time(); gcbn.fit(training_sample); time_gcbn_train = time.time() - t0

                spbn_var = LRSemiparametricBN(dag, alpha=0.05)
                t0 = time.time(); spbn_var.fit(training_sample); time_spbn_var_train = time.time() - t0

                # 2. PyBNesian Semiparametric (NR and UCV)
                spbn_nr = base_spbn_kde.clone()
                t0 = time.time(); spbn_nr.fit(training_sample); time_nr_train = time.time() - t0

                spbn_ucv = base_spbn_kde.clone()
                t0 = time.time(); spbn_ucv.fit_wbm(training_sample, pb.UCV()); time_ucv_train = time.time() - t0

                # 3. PyBNesian DPM Structured (CAVI and GPCAVI)
                spbn_cavi = base_spbn_dpm.clone()
                cavi_args = {
                    n: pb.Kwargs(inference_method=pb.CAVI(n_components=n_components_val))
                    for n, c in node_types if isinstance(c, pb.CKDEType)
                }
                t0 = time.time(); spbn_cavi.fit(training_sample, pb.Arguments(cavi_args)); time_spbn_cavi_train = time.time() - t0

                spbn_gpcavi = base_spbn_dpm.clone()
                gpcavi_args = {
                    n: pb.Kwargs(inference_method=pb.GPCAVI(n_components=n_components_val))
                    for n, c in node_types if isinstance(c, pb.CKDEType)
                }
                t0 = time.time(); spbn_gpcavi.fit(training_sample, pb.Arguments(gpcavi_args)); time_spbn_gpcavi_train = time.time() - t0

                # 4. Standalone DPMs (Joint Distribution Baselines)
                dpm_cavi = pb.DPM(nodes, pb.CAVI(n_components=n_components_val))
                t0 = time.time(); dpm_cavi.fit(training_sample); time_dpm_cavi_train = time.time() - t0

                dpm_gpcavi = pb.DPM(nodes, pb.GPCAVI(n_components=n_components_val))
                t0 = time.time(); dpm_gpcavi.fit(training_sample); time_dpm_gpcavi_train = time.time() - t0

                # 5. PyBNesian Memoized GPCAVI Variations
                spbn_mem = base_spbn_dpm.clone()
                mem_args = {
                    n: pb.Kwargs(
                        inference_method=pb.MemoizedGPCAVI(
                            batch_size=mem_batch_size, birth_freq=5, birth_max_iter=15, max_iter=memoized_iters
                        )
                    )
                    for n, c in node_types if isinstance(c, pb.CKDEType)
                }
                t0 = time.time(); spbn_mem.fit(training_sample, pb.Arguments(mem_args)); time_spbn_mem_train = time.time() - t0

                dpm_mem = pb.DPM(
                    nodes,
                    pb.MemoizedGPCAVI(
                        batch_size=mem_batch_size, birth_freq=5, birth_max_iter=15, max_iter=memoized_iters
                    )
                )
                t0 = time.time(); dpm_mem.fit(training_sample); time_dpm_mem_train = time.time() - t0

                # 6. Standalone Unstructured Joint GMM (n_components=20)
                iter_seed = 42 + iteration
                iter_context = f"{structure_size}N | {density_level} | N={train_size} | Iter {iteration + 1}/{iterations}"

                def _fit_gmm(gmm_params):
                    model = GaussianMixture(**gmm_params, random_state=iter_seed)
                    t0 = time.time()
                    model.fit(train_matrix)
                    elapsed = time.time() - t0
                    if not model.converged_:
                        warnings.warn(
                            f"GMM did not converge ({iter_context}, "
                            f"reg_covar={gmm_params['reg_covar']:.1e}, "
                            f"max_iter={gmm_params['max_iter']})."
                        )
                    return model, elapsed

                gmm, time_gmm_train = run_with_reg_covar_retry(
                    run_fn=_fit_gmm,
                    base_params=base_gmm_params,
                    method_label=f"GMM_{n_components_val}",
                    context_label=iter_context
                )

                # --- 3C. VALIDATION DATA GENERATION & MODEL EVALUATION ---
                for val_size in validation_sizes:
                    validation_sample = sampling_func(seed=1000 + iteration, N=val_size)
                    val_matrix = validation_sample[nodes].values

                    true_logdens_vec = validation_sample.apply(log_density_func, axis=1).values
                    true_slogl = float(np.sum(true_logdens_vec))

                    # Score Local Models
                    t0 = time.time(); gpcbn_slogl = float(np.sum(gpcbn.log_density(validation_sample))); time_gpcbn_pred = time.time() - t0
                    t0 = time.time(); gcbn_slogl = float(np.sum(gcbn.log_density(validation_sample))); time_gcbn_pred = time.time() - t0
                    t0 = time.time(); spbn_var_slogl = float(np.sum(spbn_var.log_density(validation_sample))); time_spbn_var_pred = time.time() - t0

                    # Score Classical PyBNesian Models
                    t0 = time.time(); nr_slogl = float(spbn_nr.slogl(validation_sample)); time_nr_pred = time.time() - t0
                    t0 = time.time(); ucv_slogl = float(spbn_ucv.slogl(validation_sample)); time_ucv_pred = time.time() - t0

                    # Score Structured DPMs
                    t0 = time.time(); spbn_cavi_slogl = float(spbn_cavi.slogl(validation_sample)); time_spbn_cavi_pred = time.time() - t0
                    t0 = time.time(); spbn_gpcavi_slogl = float(spbn_gpcavi.slogl(validation_sample)); time_spbn_gpcavi_pred = time.time() - t0
                    t0 = time.time(); spbn_mem_slogl = float(spbn_mem.slogl(validation_sample)); time_spbn_mem_pred = time.time() - t0

                    # Score Standalone DPMs
                    t0 = time.time(); dpm_cavi_slogl = float(dpm_cavi.slogl(validation_sample)); time_dpm_cavi_pred = time.time() - t0
                    t0 = time.time(); dpm_gpcavi_slogl = float(dpm_gpcavi.slogl(validation_sample)); time_dpm_gpcavi_pred = time.time() - t0
                    t0 = time.time(); dpm_mem_slogl = float(dpm_mem.slogl(validation_sample)); time_dpm_mem_pred = time.time() - t0

                    # Score Standalone Unstructured GMM
                    t0 = time.time(); gmm_slogl = float(np.sum(gmm.score_samples(val_matrix))); time_gmm_pred = time.time() - t0

                    # --- 3D. RESULT STORAGE ---
                    res = {
                        'iteration': iteration, 'structure_size': structure_size,
                        'density_level': density_level, 'training_size': train_size,
                        'validation_size': val_size, 'n_components': n_components_val, 'memoized_iters': memoized_iters,

                        'GPCBN_train_time': round(time_gpcbn_train, 4), 'GCBN_train_time': round(time_gcbn_train, 4), 'SPBN_VAR_train_time': round(time_spbn_var_train, 4),
                        'NR_train_time': round(time_nr_train, 4), 'UCV_train_time': round(time_ucv_train, 4),
                        'SPBN_CAVI_train_time': round(time_spbn_cavi_train, 4), 'SPBN_GPCAVI_train_time': round(time_spbn_gpcavi_train, 4),
                        'DPM_CAVI_train_time': round(time_dpm_cavi_train, 4), 'DPM_GPCAVI_train_time': round(time_dpm_gpcavi_train, 4),
                        'SPBN_MEM_train_time': round(time_spbn_mem_train, 4), 'DPM_MEM_train_time': round(time_dpm_mem_train, 4),
                        'GMM_train_time': round(time_gmm_train, 4),

                        'GPCBN_time_us': round(time_gpcbn_pred * 1e6, 2), 'GCBN_time_us': round(time_gcbn_pred * 1e6, 2), 'SPBN_VAR_time_us': round(time_spbn_var_pred * 1e6, 2),
                        'NR_time_us': round(time_nr_pred * 1e6, 2), 'UCV_time_us': round(time_ucv_pred * 1e6, 2),
                        'SPBN_CAVI_time_us': round(time_spbn_cavi_pred * 1e6, 2), 'SPBN_GPCAVI_time_us': round(time_spbn_gpcavi_pred * 1e6, 2),
                        'DPM_CAVI_time_us': round(time_dpm_cavi_pred * 1e6, 2), 'DPM_GPCAVI_time_us': round(time_dpm_gpcavi_pred * 1e6, 2),
                        'SPBN_MEM_time_us': round(time_spbn_mem_pred * 1e6, 2), 'DPM_MEM_time_us': round(time_dpm_mem_pred * 1e6, 2),
                        'GMM_time_us': round(time_gmm_pred * 1e6, 2),

                        'GPCBN_slogl_err': round(abs(gpcbn_slogl - true_slogl), 4), 'GCBN_slogl_err': round(abs(gcbn_slogl - true_slogl), 4), 'SPBN_VAR_slogl_err': round(abs(spbn_var_slogl - true_slogl), 4),
                        'NR_slogl_err': round(abs(nr_slogl - true_slogl), 4), 'UCV_slogl_err': round(abs(ucv_slogl - true_slogl), 4),
                        'SPBN_CAVI_slogl_err': round(abs(spbn_cavi_slogl - true_slogl), 4), 'SPBN_GPCAVI_slogl_err': round(abs(spbn_gpcavi_slogl - true_slogl), 4),
                        'DPM_CAVI_slogl_err': round(abs(dpm_cavi_slogl - true_slogl), 4), 'DPM_GPCAVI_slogl_err': round(abs(dpm_gpcavi_slogl - true_slogl), 4),
                        'SPBN_MEM_slogl_err': round(abs(spbn_mem_slogl - true_slogl), 4), 'DPM_MEM_slogl_err': round(abs(dpm_mem_slogl - true_slogl), 4),
                        'GMM_slogl_err': round(abs(gmm_slogl - true_slogl), 4)
                    }
                    results.append(res)

                del (
                    gpcbn, gcbn, spbn_var, spbn_nr, spbn_ucv,
                    spbn_cavi, spbn_gpcavi, dpm_cavi, dpm_gpcavi,
                    spbn_mem, dpm_mem, gmm, training_sample, train_matrix
                )
                gc.collect()

            iter_df = pd.DataFrame(results)
            iter_df.to_csv(results_csv, index=False)
            print(f"    ✓ Data saved incrementally -> {results_csv}")

print("\n🎉 ALL PREDICTION TIME AND LIKELIHOOD EXPERIMENTS COMPLETED SUCCESSFULLY!")