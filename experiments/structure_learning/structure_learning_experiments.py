"""
Structure Learning CPD Evaluation Experiments
=============================================

This script executes a series of structure learning experiments to evaluate how 
different Conditional Probability Distribution (CPD) learning methodologies affect 
the structural recovery of Bayesian Networks. 

While the data is generated from a known, ground-truth Bayesian Network, the models 
evaluated here do not have access to this structure. Instead, they must discover it 
from the data using a Score + Search approach (Greedy Hill-Climbing guided by a 
Cross-Validated Likelihood score). 

To simulate a realistic machine learning scenario, we do not simply evaluate a 
single predefined configuration. For each experiment, we perform a systematic grid 
search over key structural learning hyperparameters—specifically, the number of 
cross-validation folds and the search algorithm's patience values. By exploring 
this grid, we aim to identify the best possible structural recovery configuration 
for each method, mirroring how these algorithms would be tuned in practice.

The primary focus is on Semiparametric Bayesian Networks (SPBNs). We compare:
1. The original Kernel Density Estimation (KDE) approach for nonparametric nodes, 
   using standard bandwidth selectors: Normal Reference (NR) and Unbiased 
   Cross-Validation (UCV).
2. A novel architecture that maintains the SPBN structure but substitutes the CPD 
   learners for nonparametric nodes with Dirichlet Process Mixtures (DPMs), utilizing 
   Variational Inference (CAVI) and Dirichlet Process CAVI (DPCAVI).

We also include standalone DPM models (DPM_CAVI, DPM_DPCAVI). These models do not 
perform structure learning; they simply model the entire joint distribution of the 
variables as a single flat mixture. They are included as baselines to demonstrate 
that embedding DPMs inside the conditional structure of a Bayesian Network yields 
superior modeling performance compared to modeling the joint distribution blindly.

The experiments span multiple network sizes (5, 10, and 15 nodes), sample sizes, 
and varying levels of underlying distributional complexity (smooth, medium, rough).
"""

import os
import gc
import sys
import time
import random
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import pybnesian as pb



# Append parent directory to path to access the density definitions and metrics.
sys.path.append(os.path.abspath('..'))

from structural_distances import structural_hamming_distance

# Import ground-truth sampling and density evaluation functions.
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
TRAIN_N_LIST = [200, 2000, 10000]
VALIDATION_N = 10000
NUM_ITERATIONS = 10  # Number of experimental folds/repetitions per configuration.

# -- Structure Learning Search Grids --
# We explore combinations of these parameters to find the optimal search configuration.

# GRID_K_FOLD: Controls the number of cross-validation folds used to calculate 
# the out-of-sample likelihood score guiding the hill-climbing search.
GRID_K_FOLD = [5, 10]          

# GRID_PATIENCE: The patience parameter for Greedy Hill-Climbing. A patience > 0 
# allows the algorithm to accept non-improving structural changes temporarily, 
# helping it escape local optima during the DAG search.
GRID_PATIENCE = [0, 5]         

# GRID_N_COMPONENTS: The maximum number of initial mixture components allocated 
# to the Dirichlet Process Mixture (DPM) models.
GRID_N_COMPONENTS = [20]       

# BASE_TYPE_MODES: When the search algorithm starts with an empty graph, it needs 
# a baseline assumption for the node distributions. We iterate over starting them 
# all as Gaussian or all as NonParametric, allowing the algorithm to dynamically 
# mutate them later via the ChangeNodeType operator.
BASE_TYPE_MODES = ['Gaussian', 'NonParametric']

# The core methods being evaluated.
METHODS = ['NR', 'UCV', 'SPBN_CAVI', 'SPBN_DPCAVI', 'DPM_CAVI', 'DPM_DPCAVI']

# Output setup
output_dir = 'resultados_structure_learning'
os.makedirs(output_dir, exist_ok=True)


# ==============================================================================
# 2. GROUND TRUTH DEFINITIONS (5, 10, 15 NODES)
# ==============================================================================
# These definitions serve strictly as the reference for calculating the 
# Structural Hamming Distance (SHD) and guiding data generation. 
# The learning algorithms DO NOT see these graphs; they must discover them.

# 5-Node Ground Truth
gt_net_5 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    arcs=[('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
    node_types=[
        ('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()),
        ('D', pb.LinearGaussianCPDType()), ('E', pb.CKDEType())
    ]
)

# 10-Node Ground Truth
gt_net_10 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    arcs=[
        ('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'),
        ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'),
        ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')
    ],
    node_types=[
        ('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()),
        ('D', pb.LinearGaussianCPDType()), ('E', pb.LinearGaussianCPDType()),
        ('F', pb.CKDEType()), ('G', pb.CKDEType()), ('H', pb.CKDEType()),
        ('I', pb.LinearGaussianCPDType()), ('J', pb.CKDEType())
    ]
)

# 15-Node Ground Truth
gt_net_15 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
    arcs=[
        ('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'),
        ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'), ('F', 'L'), ('G', 'L'),
        ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'),
        ('K', 'M'), ('K', 'L'), ('M', 'L'), ('N', 'M'), ('O', 'M')
    ],
    node_types=[
        ('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.LinearGaussianCPDType()),
        ('D', pb.CKDEType()), ('E', pb.CKDEType()), ('F', pb.CKDEType()), ('G', pb.CKDEType()),
        ('H', pb.CKDEType()), ('I', pb.CKDEType()), ('J', pb.LinearGaussianCPDType()),
        ('K', pb.CKDEType()), ('L', pb.CKDEType()), ('M', pb.CKDEType()),
        ('N', pb.LinearGaussianCPDType()), ('O', pb.CKDEType())
    ]
)

ground_truth_networks = {5: gt_net_5, 10: gt_net_10, 15: gt_net_15}

# Mapping size and density level to their respective generation/evaluation functions.
densities_map = {
    5: {
        'smooth': (sampling_five_smooth, log_density_five_smooth), 
        'medium': (sampling_five_medium, log_density_five_medium), 
        'rough': (sampling_five_rough, log_density_five_rough)
    },
    10: {
        'smooth': (sampling_ten_smooth, log_density_ten_smooth), 
        'medium': (sampling_ten_medium, log_density_ten_medium), 
        'rough': (sampling_ten_rough, log_density_ten_rough)
    },
    15: {
        'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth), 
        'medium': (sampling_fifteen_medium, log_density_fifteen_medium), 
        'rough': (sampling_fifteen_rough, log_density_fifteen_rough)
    }
}


# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================

def get_node_types_list(nodes, type_mode, method_category):
    """
    Generates a list of initial (node, CPD_Type) pairs to seed the empty starting graph.
    The Hill-Climbing algorithm will subsequently evaluate adding edges and mutating 
    these initial node types to discover the optimal overall structure.
    """
    type_list = []
    # Standalone/Structured DPMs utilize CDPMType; standard classical SPBN utilizes CKDEType.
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

# Initialize generic operators for the structural search algorithm.
# - ArcOperatorSet allows adding, removing, or reversing edges.
# - ChangeNodeTypeSet allows swapping a node between Gaussian and Nonparametric.
operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])

# We use Greedy Hill-Climbing as the core search heuristic.
hc = pb.GreedyHillClimbing()
ucv_selector = pb.UCV()

for structure_size in STRUCTURE_SIZES:
    for density_level in DENSITY_LEVELS:
        for train_N in TRAIN_N_LIST:
            
            print(f"\n{'='*80}")
            print(f"STRUCTURE LEARNING: {structure_size} Nodes | Density: {density_level} | Train N: {train_N}")
            print(f"{'='*80}")
            
            # Retrieve ground truth graph and appropriate analytical density functions
            sampling_func, log_density_func = densities_map[structure_size][density_level]
            gt_net = ground_truth_networks[structure_size]
            nodes = list(gt_net.nodes())
            
            # Convert true DAG to a Partially Directed Acyclic Graph (PDAG) 
            # to accurately calculate the Structural Hamming Distance (SHD).
            gt_pdag = pb.Dag(nodes, gt_net.arcs()).to_pdag()
            
            experiment_results = []
            csv_path = os.path.join(output_dir, f"grid_structure_{structure_size}N_{density_level}_{train_N}.csv")
            
            for iteration in range(NUM_ITERATIONS):
                print(f"\n>>> ITERATION {iteration + 1}/{NUM_ITERATIONS}")

                # --- 4A. DATA GENERATION ---
                # Generate independent train and validation datasets based on the true underlying density.
                train_df = sampling_func(seed=iteration, N=train_N)
                val_df = sampling_func(seed=1000 + iteration, N=VALIDATION_N)
                
                # Compute the exact mathematical likelihood of the validation data 
                # to calculate the absolute predictive error later.
                true_logdens = val_df.apply(log_density_func, axis=1).values
                true_slogl = float(np.sum(true_logdens))
                
                # --- 4B. METHOD ITERATION & GRID SETUP ---
                for method in METHODS:
                    # Categorize the method to determine which hyperparameter grids to loop over.
                    if method.startswith('DPM_'): 
                        # Standalone DPMs model the joint distribution directly; they don't do structure learning.
                        # Thus, we bypass the structural type modes, folds, and patience.
                        type_modes_to_run = ['Baseline']
                        k_folds_to_run = [-1]
                        patiences_to_run = [-1]
                        comps_to_run = GRID_N_COMPONENTS
                        method_cat = 'Standalone_DPM'
                        
                    elif method in ['NR', 'UCV']: 
                        # Standard PyBNesian methods utilize structural grids (folds, patience, types)
                        # but do not utilize Dirichlet mixture components.
                        type_modes_to_run = BASE_TYPE_MODES
                        k_folds_to_run = GRID_K_FOLD
                        patiences_to_run = GRID_PATIENCE
                        comps_to_run = [-1]
                        method_cat = 'Standard'
                        
                    else: 
                        # DPM-based SPBNs (SPBN_CAVI, SPBN_DPCAVI) require searching over ALL grids:
                        # Structural parameters (folds, patience, starting types) AND mixture components.
                        type_modes_to_run = BASE_TYPE_MODES
                        k_folds_to_run = GRID_K_FOLD
                        patiences_to_run = GRID_PATIENCE
                        comps_to_run = GRID_N_COMPONENTS
                        method_cat = 'DPM'
                        
                    for t_mode in type_modes_to_run:
                        
                        # Initialize the starting empty graph with the baseline node types.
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
                                                
                                            # Fit the flat mixture directly to the training data.
                                            est_model.fit(train_df)
                                            total_time = time.time() - t_start
                                            
                                            val_slogl = float(est_model.slogl(val_df))
                                            shd_val = np.nan # Standalone DPMs have no graph structure to measure against SHD
                                            n_edges_final = 0

                                        # --------------------------------------------------
                                        # 4D. BAYESIAN NETWORKS WITH STRUCTURE LEARNING
                                        # --------------------------------------------------
                                        else:
                                            # Setup the Cross-Validated Likelihood scoring objective.
                                            if method in ['NR', 'UCV']:
                                                score_obj = pb.ValidatedLikelihood(train_df, seed=10, k=k_cv)
                                                args_obj = None 
                                                
                                            elif method in ['SPBN_CAVI', 'SPBN_DPCAVI']:
                                                dpm_args = {}
                                                cdpm_ref = pb.CDPMType() 
                                                
                                                # Bind specific Variational Inference methods (CAVI/DPCAVI) 
                                                # to all nonparametric nodes in the network.
                                                for node_name in nodes:
                                                    dict_key = (node_name, cdpm_ref) 
                                                    if method == 'SPBN_CAVI':
                                                        dpm_args[dict_key] = pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp))
                                                    else:
                                                        dpm_args[dict_key] = pb.Kwargs(inference_method=pb.DPCAVI(n_components=n_comp))
                                                
                                                args_obj = pb.Arguments(dpm_args) if dpm_args else pb.Arguments()
                                                
                                                # Supply the inference arguments to the scoring objective so that 
                                                # temporary models evaluated during the search use the right DPM parameters.
                                                score_obj = pb.ValidatedLikelihood(train_df, seed=10, k=k_cv, construction_args=args_obj)
                                            
                                            current_start = start_graph.clone()
                                            t_start = time.time()
                                            
                                            # Execute Greedy Hill-Climbing Search.
                                            if method == 'UCV':
                                                # UCV requires specialized bandwidth matrix estimation operators.
                                                est_model = hc.estimate_wbm(
                                                    operators=operators, score=score_obj, 
                                                    start=current_start, epsilon=0.01, patience=patience,
                                                    m_bselector=ucv_selector
                                                )
                                                est_model.fit_wbm(train_df, ucv_selector)
                                            else:
                                                est_model = hc.estimate(
                                                    operators=operators, score=score_obj, 
                                                    start=current_start, epsilon=0.01, patience=patience
                                                )
                                                if args_obj is not None:
                                                    est_model.fit(train_df, args_obj)
                                                else:
                                                    est_model.fit(train_df)
                                                    
                                            total_time = time.time() - t_start
                                            
                                            # Evaluate the structurally recovered model against validation data.
                                            val_slogl = float(est_model.slogl(val_df))
                                            
                                            # Convert the learned DAG to a PDAG to calculate the SHD
                                            # SHD measures the number of edge additions, deletions, or reversals 
                                            # required to match the ground truth graph.
                                            est_pdag = pb.Dag(est_model.nodes(), est_model.arcs()).to_pdag()
                                            shd_val = structural_hamming_distance(est_pdag, gt_pdag)
                                            n_edges_final = est_model.num_arcs()

                                            # Release C++ backend memory
                                            del score_obj
                                            del current_start

                                        # --------------------------------------------------
                                        # 4E. LOG & STORE METRICS
                                        # --------------------------------------------------
                                        print(f"  [OK] {run_desc:<45} | SHD: {shd_val!s:<5} | Time: {total_time:<6.2f}s")
                                        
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
                                        gc.collect()
                                        
                                    # Save dynamically to prevent data loss on crash
                                    pd.DataFrame(experiment_results).to_csv(csv_path, index=False)

print("\n🎉 ALL STRUCTURE LEARNING EXPERIMENTS COMPLETED SUCCESSFULLY!")