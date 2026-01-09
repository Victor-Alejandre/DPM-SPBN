import os
import gc
import pandas as pd
import pybnesian as pb
import time
import numpy as np
import warnings
import matplotlib
import itertools
import random

# ========================================
# CRASH-PROOF MATPLOTLIB SETUP
# ========================================
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()
matplotlib.pyplot.close('all')

# Import sampling and log density functions
from densities import (
    sampling_fifteen_smooth, sampling_fifteen_medium, sampling_fifteen_rough,
    log_density_fifteen_smooth, log_density_fifteen_medium, log_density_fifteen_rough,
    sampling_ten_smooth, sampling_ten_medium, sampling_ten_rough,
    log_density_ten_smooth, log_density_ten_medium, log_density_ten_rough,
    sampling_five_smooth, sampling_five_medium, sampling_five_rough,
    log_density_five_smooth, log_density_five_medium, log_density_five_rough
)

from structural_distances import structural_hamming_distance

try:
    import seaborn as sns
    _HAS_SNS = True
except ImportError:
    _HAS_SNS = False

# ========================================
# SETTINGS & GRID CONFIGURATION
# ========================================
STRUCTURE_SIZES = [15]
DENSITY_LEVELS = ['smooth', 'medium', 'rough']
TRAIN_N_LIST = [200]
VALIDATION_N = 1000
NUM_FOLDS = 10

# --- EXPERIMENTAL GRID PARAMETERS ---
GRID_TEST_RATIOS = [0.1, 0.2]    # Test ratios for Hold-Out Likelihood
GRID_PATIENCE = [0, 5]           # Patience for Hill Climbing
NUM_RANDOM_DAGS = 5              # Number of random structural starts (in addition to Empty)

# ========================================
# GROUND TRUTH DEFINITIONS
# ========================================
# 15 Nodes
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

# 10 Nodes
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

# 5 Nodes
gt_net_5 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    arcs=[('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
    node_types=[
        ('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()),
        ('D', pb.LinearGaussianCPDType()), ('E', pb.CKDEType())
    ]
)

ground_truth_networks = {5: gt_net_5, 10: gt_net_10, 15: gt_net_15}

densities_map = {
    5: {'smooth': (sampling_five_smooth, log_density_five_smooth), 'medium': (sampling_five_medium, log_density_five_medium), 'rough': (sampling_five_rough, log_density_five_rough)},
    10: {'smooth': (sampling_ten_smooth, log_density_ten_smooth), 'medium': (sampling_ten_medium, log_density_ten_medium), 'rough': (sampling_ten_rough, log_density_ten_rough)},
    15: {'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth), 'medium': (sampling_fifteen_medium, log_density_fifteen_medium), 'rough': (sampling_fifteen_rough, log_density_fifteen_rough)}
}

# ========================================
# INITIALIZATION HELPERS
# ========================================

def generate_random_arcs(nodes, seed, density=0.3):
    """Generates random arcs ensuring acyclicity (via random topological sort)."""
    random.seed(seed)
    perm = list(nodes)
    random.shuffle(perm)
    arcs = []
    # Only add edges i -> j where i appears before j in perm
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if random.random() < density:
                arcs.append((perm[i], perm[j]))
    return arcs

def get_node_types_list(nodes, type_mode, method_category, seed):
    """
    Returns a list of (node, type_object) based on the mode.
    
    Args:
        type_mode: 'Gaussian', 'NonParametric', or 'Mixed'
        method_category: 'DPM' or 'Standard' (NR/UCV)
    """
    random.seed(seed)
    type_list = []
    
    # Determine the NP type class based on method
    if method_category == 'DPM':
        np_class = pb.CDPMType()
    else:
        np_class = pb.CKDEType()
    
    gauss_class = pb.LinearGaussianCPDType()
    
    for node in nodes:
        if type_mode == 'Gaussian':
            t = gauss_class
        elif type_mode == 'NonParametric':
            t = np_class
        elif type_mode == 'Mixed':
            # 50% chance of either
            t = gauss_class if random.random() < 0.5 else np_class
        else:
            t = gauss_class # Fallback
            
        type_list.append((node, t))
        
    return type_list

def create_bn_object(nodes, arcs, type_list, method_category):
    """Factory to create the correct BN object with given arcs and types."""
    if method_category == 'DPM':
        # Ensure types are compatible with DPM (CDPMType or LinearGaussian)
        return pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=type_list)
    else:
        # Standard SemiparametricBN (NR/UCV)
        return pb.SemiparametricBN(nodes, arcs=arcs, node_types=type_list)

# ========================================
# MAIN EXPERIMENT LOOP
# ========================================

for structure_size in STRUCTURE_SIZES:
    for density_level in DENSITY_LEVELS:
        for train_N in TRAIN_N_LIST:
            

            
            print(f"\n{'#'*80}")
            print(f"EXPERIMENT: {structure_size} Nodes | Density: {density_level} | N: {train_N}")
            print(f"{'#'*80}")
            
            sampling_func, log_density_func = densities_map[structure_size][density_level]
            gt_net = ground_truth_networks[structure_size]
            nodes = gt_net.nodes()
            gt_pdag = pb.Dag(nodes, gt_net.arcs()).to_pdag()
            
            experiment_results = []
            
            csv_path = f"resultados_structure_learning/grid_detailed_{structure_size}N_{density_level}_{train_N}_holdout.csv"
            os.makedirs("resultados_structure_learning", exist_ok=True)
            
            operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
            hc = pb.GreedyHillClimbing()
            
            # Methods to run
            methods = ['NR', 'DPM']
            
            for fold in range(NUM_FOLDS):
                print(f"\n>>> FOLD {fold+1}/{NUM_FOLDS}")
                
                # 1. Data Generation
                train_df = sampling_func(seed=fold, N=train_N)
                val_df = sampling_func(seed=1000 + fold, N=VALIDATION_N)
                
                # 2. Ground Truth Score
                true_logdens = val_df.apply(log_density_func, axis=1).values
                true_slogl = float(np.sum(true_logdens))
                
                # 3. Define Structural Bases (Arcs)
                # List of (Label, Arcs, Seed)
                structural_bases = []
                
                # A. Empty Structure
                structural_bases.append(('Empty', [], None))
                
                # B. Random Structures (5 distinct DAGs per fold)
                for r_i in range(NUM_RANDOM_DAGS):
                    r_seed = fold * 1000 + r_i
                    rand_arcs = generate_random_arcs(nodes, seed=r_seed)
                    structural_bases.append((f'Rand_{r_i+1}', rand_arcs, r_seed))
                
                # 4. Iterate Methods -> Structures -> Types -> Grid Params
                for method in methods:
                    
                    method_cat = 'DPM' if method == 'DPM' else 'Standard'
                    
                    for (struct_label, arcs, struct_seed) in structural_bases:
                        
                        # Define the 3 Type Modes for this structure
                        # For 'Mixed', we need a seed. Use struct_seed if exists, else a fixed one for Empty.
                        type_seed = struct_seed if struct_seed is not None else (fold * 999)
                        
                        type_modes = ['Gaussian', 'NonParametric', 'Mixed']
                        
                        for t_mode in type_modes:
                            
                            # Construct the initial graph object
                            # We create a fresh seed for mixed types to ensure variety across folds/structs
                            # but consistency within this specific config
                            mix_seed = type_seed + hash(t_mode) % 10000
                            
                            init_types = get_node_types_list(nodes, t_mode, method_cat, seed=mix_seed)
                            start_graph = create_bn_object(nodes, arcs, init_types, method_cat)
                            
                            # Inner Grid: Test Ratios and Patience
                            for test_ratio in GRID_TEST_RATIOS:
                                for patience in GRID_PATIENCE:
                                    
                                    # Unique ID for logging
                                    run_desc = f"{method}|{struct_label}|{t_mode}|t{test_ratio}|p{patience}"
                                    
                                    # Create Score
                                    score_obj = pb.HoldoutLikelihood(train_df, test_ratio=test_ratio, seed=10)
                                    
                                    t0 = time.time()
                                    try:
                                        # Clone start graph to avoid mutation overlap
                                        # (Although estimate creates a copy, it's safer)
                                        current_start = create_bn_object(nodes, arcs, init_types, method_cat)
                                        
                                        # --- ESTIMATION ---
                                        if method == 'NR':
                                        print(f"    Starting estimation for {run_desc}")
                                        est_bn = hc.estimate(
                                            operators=operators, score=score_obj, start=current_start, 
                                            epsilon=0.01, patience=patience
                                        )
                                        print(f"    Estimation done for {run_desc}")
                                        print(f"    Starting fit for {run_desc}")
                                        est_bn.fit(train_df)
                                        print(f"    Fit done for {run_desc}")
                                            est_bn = hc.estimate_wbm(
                                                operators=operators, score=score_obj, start=current_start, 
                                                epsilon=0.01, patience=patience, m_bselector=pb.UCV()
                                            )
                                            est_bn.fit_wbm(train_df, pb.UCV())
                                            
                                        elif method == 'DPM':
                                            est_bn = hc.estimate(
                                                operators=operators, score=score_obj, start=current_start,
                                                epsilon=0.01, patience=patience
                                            )
                                            est_bn.fit(train_df)
                                        
                                        elapsed = time.time() - t0
                                        
                                        # --- METRICS ---
                                        val_slogl = float(est_bn.slogl(val_df))
                                        est_pdag = pb.Dag(est_bn.nodes(), est_bn.arcs()).to_pdag()
                                        shd_val = structural_hamming_distance(est_pdag, gt_pdag)
                                        
                                        # --- SAVE RESULT ---
                                        experiment_results.append({
                                            'fold': fold + 1,
                                            'method': method,
                                            'init_struct': struct_label,   # Empty, Rand_1, etc.
                                            'init_types': t_mode,          # Gaussian, NP, Mixed
                                            'test_ratio': test_ratio,
                                            'patience': patience,
                                            'shd': shd_val,
                                            'slogl': val_slogl,
                                            'abs_slogl_err': abs(val_slogl - true_slogl),
                                            'time': elapsed,
                                            'n_edges_final': est_bn.num_arcs(),
                                            'true_slogl': true_slogl
                                        })
                                        
                                        # ==========================================
                                        # OPTION 1: FORCE GC CLEANUP
                                        # ==========================================
                                        # Explicitly delete objects holding OpenCL references
                                        del est_bn
                                        del score_obj
                                        del current_start
                                        
                                        # Force Python to run the Garbage Collector immediately
                                        # This triggers the C++ destructors to release GPU memory
                                        gc.collect() 
                                        # ==========================================
                                        
                                    except Exception as e:
                                        print(f"    [ERR] {run_desc}: {e}")
                                        
                                        # Optional: You might want to force clean up on error too
                                        if 'est_bn' in locals(): del est_bn
                                        if 'score_obj' in locals(): del score_obj
                                        gc.collect()
                                    
                                    # Save results after each case to prevent data loss
                                    df_res = pd.DataFrame(experiment_results)
                                    df_res['config_id'] = (
                                        df_res['method'] + "_" + 
                                        df_res['init_struct'] + "_" + 
                                        df_res['init_types'] + "_" +
                                        "t" + df_res['test_ratio'].astype(str) + "_" +
                                        "p" + df_res['patience'].astype(str)
                                    )
                                    df_res.to_csv(csv_path, index=False)

                    
                    # Save results after each method to prevent data loss
                    df_res = pd.DataFrame(experiment_results)
                    df_res['config_id'] = (
                        df_res['method'] + "_" + 
                        df_res['init_struct'] + "_" + 
                        df_res['init_types'] + "_" +
                        "t" + df_res['test_ratio'].astype(str) + "_" +
                        "p" + df_res['patience'].astype(str)
                    )
                    df_res.to_csv(csv_path, index=False)

                
                # Save results after each fold to prevent data loss
                df_res = pd.DataFrame(experiment_results)
                df_res['config_id'] = (
                    df_res['method'] + "_" + 
                    df_res['init_struct'] + "_" + 
                    df_res['init_types'] + "_" +
                    "t" + df_res['test_ratio'].astype(str) + "_" +
                    "p" + df_res['patience'].astype(str)
                )
                df_res.to_csv(csv_path, index=False)
                print(f"\n✓ Saved Grid Results (Fold {fold+1}/{NUM_FOLDS}) -> {csv_path}")
            
            # ========================================
            # SAVE & SUMMARIZE FOR THIS CONFIG
            # ========================================
            df_res = pd.DataFrame(experiment_results)
            
            # Create a composite ID for grouping/plotting
            df_res['config_id'] = (
                df_res['method'] + "_" + 
                df_res['init_struct'] + "_" + 
                df_res['init_types'] + "_" +
                "t" + df_res['test_ratio'].astype(str) + "_" +
                "p" + df_res['patience'].astype(str)
            )
            
            df_res.to_csv(csv_path, index=False)
            print(f"\n✓ Final Grid Results Saved -> {csv_path}")
            
            # --- SUMMARY TABLES ---
            # 1. High-level summary by Method + Init Mode (Averaging K and Patience)
            summary_high = df_res.groupby(['method', 'init_types']).agg({
                'shd': 'mean', 'abs_slogl_err': 'mean', 'time': 'mean'
            }).reset_index().sort_values('shd')
            
            print(f"\n--- Summary by Node Type Mode (Avg over all structures/params) ---")
            print(summary_high.to_string(index=False))
            
            # 2. Top 10 Configurations (Specific params)
            summary_detailed = df_res.groupby(['config_id']).agg({
                'shd': 'mean', 'abs_slogl_err': 'mean', 'time': 'mean'
            }).reset_index().sort_values('shd')
            
            print(f"\n--- Top 10 Best Specific Configurations (by SHD) ---")
            print(summary_detailed.head(10).to_string(index=False))
            
            # --- PLOTTING ---
            try:
                # We want to see the impact of (Gaussian vs NP vs Mixed) across methods
                plt.figure(figsize=(12, 6))
                
                if _HAS_SNS:
                    # Facet plot might be too complex, let's do a grouped boxplot
                    # X = Method, Y = SHD, Hue = init_types
                    sns.boxplot(data=df_res, x='method', y='shd', hue='init_types')
                    plt.title(f"SHD Distribution by Method & Init Type ({structure_size}N {density_level})")
                else:
                    # Simple fallback
                    df_res.boxplot(column='shd', by=['method', 'init_types'], rot=45)
                    plt.title(f"SHD - {structure_size}N {density_level}")
                    plt.suptitle("") # Remove auto-generated suptitle
                
                plt.tight_layout()
                plt.savefig(f"resultados_structure_learning/plot_types_{structure_size}N_{density_level}.png", dpi=150)
                plt.close()
                print(f"✓ Saved Type Comparison Plot")

            except Exception as e:
                print(f"⚠️ Plotting Error: {e}")


print("\n🎉 EXTENDED GRID SEARCH COMPLETED!")
