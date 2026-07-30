"""
High-Volume Structure Learning CPD Evaluation Experiments
=========================================================

This script is a specialized modification of the primary structure learning pipeline 
(detailed extensively in `structure_learning_experiments.py`). It is designed to 
accommodate experiments with larger sample sizes where certain traditional operations—
specifically, structural search and parameter fitting using Unbiased Cross-Validation 
(UCV)—become computationally intractable.

To maintain feasibility on massive datasets while still evaluating UCV, we apply a 
two-stage learning approach for the `NR_UCV` method:
1. Structure Learning: The Greedy Hill-Climbing search explores candidate DAGs using 
   a Cross-Validated Likelihood score based strictly on Normal Reference (NR).
2. Parameter Fitting: Once the optimal structure is identified, the final CPD 
   parameters are fitted using UCV. 
   
Crucially, if the dataset reaches or exceeds 100,000 samples, standard UCV will 
exhaust system memory. In this special case, the script automatically substitutes 
standard UCV with a Subagged (Subsample Aggregating) UCV methodology. This approach 
fits an ensemble of models on smaller random subsamples and averages their predictions, 
circumventing the bottleneck. The Subagged UCV logic is imported cleanly from the 
external `auxiliary_models.py` module.

As with the standard experiments, we perform a grid search over key hyperparameters 
(cross-validation folds and search patience) to simulate a realistic scenario where 
models are tuned to find the best configuration, rather than relying on a single 
predefined setup.

We compare Semiparametric Bayesian Networks (SPBNs) using classical KDE bandwidths 
(NR, NR_UCV) against SPBNs utilizing Dirichlet Process Mixtures (CAVI, DPCAVI). We 
also include standalone unstructured DPMs as baselines to demonstrate the value of 
embedding these mixtures within a conditional network structure.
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


# Append the parent directory to access auxiliary_models and densities
sys.path.append(os.path.abspath('..'))

from structural_distances import structural_hamming_distance

# Import the Subagged UCV wrapper to handle computational costs of massive datasets
try:
    from auxiliary_models import SubaggedUCV
except ImportError:
    print("Warning: 'auxiliary_models.py' not found in parent directory. Please ensure it is present.")

# Import ground-truth sampling and density evaluation functions
from densities import (
    sampling_five_smooth, log_density_five_smooth,
    sampling_five_medium, log_density_five_medium,
    sampling_five_rough, log_density_five_rough,
    
    sampling_ten_smooth, log_density_ten_smooth,
    sampling_ten_medium, log_density_ten_medium,
    sampling_ten_rough, log_density_ten_rough,
    
    sampling_fifteen_smooth, log_density_fifteen_smooth,
    sampling_fifteen_medium, log_density_fifteen_medium,
    sampling_fifteen_rough, log_density_fifteen_rough
)

# Ignore deprecation warnings for cleaner output logs
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==============================================================================
# 1. EXPERIMENT HYPERPARAMETERS & SEARCH GRIDS
# ==============================================================================

# -- Global Experiment Hyperparameters --
STRUCTURE_SIZES = [5, 10, 15]
DENSITY_LEVELS = ['smooth', 'medium', 'rough']
# We focus on high data volumes here. The conditional logic below will trigger 
# the subagged UCV specifically for sizes >= 100000.
TRAIN_N_LIST = [50000, 100000]
VALIDATION_N = 1000
NUM_ITERATIONS = 10  

# -- Structure Learning Search Grids --
# GRID_K_FOLD: Cross-validation folds for the out-of-sample likelihood scoring.
GRID_K_FOLD = [5, 10]
# GRID_PATIENCE: Hill-Climbing patience to allow temporary non-improving steps.
GRID_PATIENCE = [0, 5]
# GRID_N_COMPONENTS: Number of initial mixture components for DPM variants.
GRID_N_COMPONENTS = [10, 20]

# Initial node assumptions before the search starts changing types dynamically.
BASE_TYPE_MODES = ['Gaussian', 'NonParametric']

# Evaluated methods. NR_UCV replaces standard UCV for structural search scalability.
METHODS = ['SPBN_CAVI', 'SPBN_DPCAVI', 'DPM_CAVI', 'DPM_DPCAVI', 'NR', 'NR_UCV']

# Output setup
output_dir = 'resultados_structure_learning'
os.makedirs(output_dir, exist_ok=True)

# ==============================================================================
# 2. GROUND TRUTH DEFINITIONS (5, 10, 15 NODES)
# ==============================================================================
# Used strictly as the reference for Structural Hamming Distance (SHD) and data generation.

gt_net_5 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    arcs=[('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), 
                ('D', pb.LinearGaussianCPDType()), ('E', pb.CKDEType())]
)

gt_net_10 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    arcs=[('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), 
          ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), 
          ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), 
                ('D', pb.LinearGaussianCPDType()), ('E', pb.LinearGaussianCPDType()), 
                ('F', pb.CKDEType()), ('G', pb.CKDEType()), ('H', pb.CKDEType()), 
                ('I', pb.LinearGaussianCPDType()), ('J', pb.CKDEType())]
)

gt_net_15 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
    arcs=[('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), 
          ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'), ('F', 'L'), ('G', 'L'), 
          ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), 
          ('K', 'M'), ('K', 'L'), ('M', 'L'), ('N', 'M'), ('O', 'M')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.LinearGaussianCPDType()), 
                ('D', pb.CKDEType()), ('E', pb.CKDEType()), ('F', pb.CKDEType()), ('G', pb.CKDEType()), 
                ('H', pb.CKDEType()), ('I', pb.CKDEType()), ('J', pb.LinearGaussianCPDType()), 
                ('K', pb.CKDEType()), ('L', pb.CKDEType()), ('M', pb.CKDEType()), 
                ('N', pb.LinearGaussianCPDType()), ('O', pb.CKDEType())]
)

ground_truth_networks = {5: gt_net_5, 10: gt_net_10, 15: gt_net_15}

densities_map = {
    5: {'smooth': (sampling_five_smooth, log_density_five_smooth), 'medium': (sampling_five_medium, log_density_five_medium), 'rough': (sampling_five_rough, log_density_five_rough)},
    10: {'smooth': (sampling_ten_smooth, log_density_ten_smooth), 'medium': (sampling_ten_medium, log_density_ten_medium), 'rough': (sampling_ten_rough, log_density_ten_rough)},
    15: {'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth), 'medium': (sampling_fifteen_medium, log_density_fifteen_medium), 'rough': (sampling_fifteen_rough, log_density_fifteen_rough)}
}


# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================

def get_node_types_list(nodes, type_mode, method_category):
    """
    Generates a list of initial (node, CPD_Type) pairs to seed the empty starting graph.
    """
    type_list = []
    np_class = pb.CDPMType() if method_category == 'DPM' else pb.CKDEType()
    gauss_class = pb.LinearGaussianCPDType()
    
    for node in nodes:
        if type_mode == 'Gaussian':
            t = gauss_class
        elif type_mode == 'NonParametric':
            t = np_class
        else:
            raise ValueError(f"Unsupported type mode: {type_mode}")
        type_list.append((node, t))
        
    return type_list


# ==============================================================================
# 4. MAIN EXPERIMENT EXECUTION LOOP
# ==============================================================================

operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
hc = pb.GreedyHillClimbing()

for structure_size in STRUCTURE_SIZES:
    for density_level in DENSITY_LEVELS:
        for train_N in TRAIN_N_LIST:
            
            print(f"\n{'='*80}")
            print(f"HIGH-VOLUME STRUCTURE LEARNING: {structure_size} Nodes | Density: {density_level} | Train N: {train_N}")
            print(f"{'='*80}")
            
            # Retrieve ground truth graph and analytical density functions
            sampling_func, log_density_func = densities_map[structure_size][density_level]
            gt_net = ground_truth_networks[structure_size]
            nodes = list(gt_net.nodes())
            
            # Convert true DAG to a PDAG to calculate the Structural Hamming Distance (SHD)
            gt_pdag = pb.Dag(nodes, gt_net.arcs()).to_pdag()
            
            experiment_results = []
            csv_path = os.path.join(output_dir, f"grid_combined_{structure_size}N_{density_level}_{train_N}.csv")
            
            for iteration in range(NUM_ITERATIONS):
                print(f"\n>>> ITERATION {iteration+1}/{NUM_ITERATIONS}")

                # --- 4A. DATA GENERATION ---
                train_df = sampling_func(seed=iteration, N=train_N)
                val_df = sampling_func(seed=1000 + iteration, N=VALIDATION_N)
                
                true_logdens = val_df.apply(log_density_func, axis=1).values
                true_slogl = float(np.sum(true_logdens))
                
                # --- 4B. METHOD ITERATION & GRID SETUP ---
                for method in METHODS:
                    # Categorize method to determine which hyperparameter grids to search
                    if method.startswith('DPM_'):
                        type_modes_to_run = ['Baseline']
                        k_folds_to_run = [-1]
                        patiences_to_run = [-1]
                        comps_to_run = GRID_N_COMPONENTS
                        method_cat = 'Standalone_DPM'
                        
                    elif method in ['NR', 'NR_UCV']:
                        type_modes_to_run = BASE_TYPE_MODES
                        k_folds_to_run = GRID_K_FOLD
                        patiences_to_run = GRID_PATIENCE
                        comps_to_run = [-1] 
                        method_cat = 'Standard'
                        
                    else: # DPM-based SPBN methods
                        type_modes_to_run = BASE_TYPE_MODES
                        k_folds_to_run = GRID_K_FOLD
                        patiences_to_run = GRID_PATIENCE
                        comps_to_run = GRID_N_COMPONENTS
                        method_cat = 'DPM'
                        
                    for t_mode in type_modes_to_run:
                        
                        # Initialize starting empty graph
                        if method_cat in ['Standard', 'DPM']:
                            init_types = get_node_types_list(nodes, t_mode, method_cat)
                            if method_cat == 'DPM':
                                start_graph = pb.DPMSemiparametricBN(nodes, arcs=[], node_types=init_types)
                            else:
                                start_graph = pb.SemiparametricBN(nodes, arcs=[], node_types=init_types)
                        
                        for k_cv in k_folds_to_run:
                            for patience in patiences_to_run:
                                for n_comp in comps_to_run:
                                    
                                    run_desc = f"{method}|{t_mode}|k{k_cv}|p{patience}|c{n_comp}"
                                    
                                    try:
                                        # --------------------------------------------------
                                        # 4C. STANDALONE DPM (Joint Distribution Baseline)
                                        # --------------------------------------------------
                                        if method_cat == 'Standalone_DPM':
                                            t_start = time.time()
                                            
                                            if method == 'DPM_CAVI':
                                                est_model = pb.DPM(nodes, pb.CAVI(n_components=n_comp))
                                            else:
                                                est_model = pb.DPM(nodes, pb.DPCAVI(n_components=n_comp))
                                                
                                            est_model.fit(train_df)
                                            total_time = time.time() - t_start
                                            
                                            val_slogl = float(est_model.slogl(val_df))
                                            shd_val = np.nan
                                            n_edges_final = 0

                                        # --------------------------------------------------
                                        # 4D. BAYESIAN NETWORKS WITH STRUCTURE LEARNING
                                        # --------------------------------------------------
                                        else:
                                            # Setup Likelihood Score based on the method
                                            if method in ['NR', 'NR_UCV']:
                                                # ValidatedLikelihood inherently uses Normal Reference (NR) for speed
                                                score_obj = pb.ValidatedLikelihood(train_df, seed=10, k=k_cv)
                                                args_obj = None 
                                                
                                            elif method in ['SPBN_CAVI', 'SPBN_DPCAVI']:
                                                dpm_args = {}
                                                cdpm_ref = pb.CDPMType() 
                                                
                                                for node_name in nodes:
                                                    dict_key = (node_name, cdpm_ref) 
                                                    if method == 'SPBN_CAVI':
                                                        dpm_args[dict_key] = pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp))
                                                    else:
                                                        dpm_args[dict_key] = pb.Kwargs(inference_method=pb.DPCAVI(n_components=n_comp))
                                                
                                                args_obj = pb.Arguments(dpm_args) if dpm_args else pb.Arguments()
                                                score_obj = pb.ValidatedLikelihood(train_df, seed=10, k=k_cv, construction_args=args_obj)
                                            
                                            current_start = start_graph.clone()
                                            t_start = time.time()
                                            
                                            # --- Structure Search Phase ---
                                            # All methods here perform greedy search guided by the `score_obj` initialized above.
                                            est_model = hc.estimate(
                                                operators=operators, score=score_obj, 
                                                start=current_start, epsilon=0.01, patience=patience
                                            )
                                            
                                            # --- Parameter Fitting Phase ---
                                            if method == 'NR':
                                                # Standard fit using Normal Reference rules
                                                est_model.fit(train_df)
                                                val_slogl = float(est_model.slogl(val_df))
                                                
                                            elif method == 'NR_UCV':
                                                # Parameter fitting uses UCV. However, if data is >= 100k, we must use 
                                                # the Subagged ensemble to prevent memory and computational failure.
                                                if train_N >= 100000:
                                                    ensemble = SubaggedUCV(base_network=est_model, n_estimators=10, base_sample_size=30000)
                                                    ensemble.fit(train_df)
                                                    val_slogl = float(ensemble.slogl(val_df))
                                                else:
                                                    # Normal UCV behavior for smaller sample sizes
                                                    ucv_selector = pb.UCV()
                                                    est_model.fit_wbm(train_df, ucv_selector)
                                                    val_slogl = float(est_model.slogl(val_df))
                                                    
                                            else:
                                                # Parameter fitting for DPM-based variants (CAVI / DPCAVI)
                                                est_model.fit(train_df, args_obj)
                                                val_slogl = float(est_model.slogl(val_df))
                                                    
                                            total_time = time.time() - t_start
                                            
                                            # Extract Structural Metrics
                                            est_pdag = pb.Dag(est_model.nodes(), est_model.arcs()).to_pdag()
                                            shd_val = structural_hamming_distance(est_pdag, gt_pdag)
                                            n_edges_final = est_model.num_arcs()

                                            # Release C++ backend memory
                                            del score_obj
                                            del current_start
                                            if method == 'NR_UCV' and train_N >= 100000:
                                                del ensemble

                                        # --------------------------------------------------
                                        # 4E. LOG & STORE METRICS
                                        # --------------------------------------------------
                                        print(f"  [OK] {run_desc:<45} | SHD: {shd_val:<3} | Total Time: {total_time:<6.2f}s")
                                        
                                        experiment_results.append({
                                            'structure_size': structure_size,
                                            'density_level': density_level,
                                            'train_n': train_N,
                                            'iteration': iteration + 1,
                                            'method': method,
                                            'init_types': t_mode,
                                            'k_fold': k_cv,
                                            'patience': patience,
                                            'n_components': n_comp,
                                            'shd': shd_val,
                                            'slogl': val_slogl,
                                            'abs_slogl_err': abs(val_slogl - true_slogl),
                                            'total_time': total_time,
                                            'n_edges_final': n_edges_final,
                                            'true_slogl': true_slogl
                                        })
                                        
                                        del est_model
                                        gc.collect() 
                                        
                                    except Exception as e:
                                        print(f"  [ERR] {run_desc}: {e}")
                                        if 'est_model' in locals(): del est_model
                                        if 'score_obj' in locals(): del score_obj
                                        if 'ensemble' in locals(): del ensemble
                                        gc.collect()
                                        
                                    # Save dynamically to prevent data loss on crash
                                    df_res = pd.DataFrame(experiment_results)
                                    df_res.to_csv(csv_path, index=False)

print("\n🎉 ALL HIGH-VOLUME STRUCTURE LEARNING EXPERIMENTS COMPLETED SUCCESSFULLY!")