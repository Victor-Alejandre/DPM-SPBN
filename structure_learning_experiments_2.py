import os
import gc
import pandas as pd
import pybnesian as pb
import time
import numpy as np
import random

from densities import (
    sampling_fifteen_smooth, sampling_fifteen_medium, sampling_fifteen_rough,
    log_density_fifteen_smooth, log_density_fifteen_medium, log_density_fifteen_rough,
    sampling_ten_smooth, sampling_ten_medium, sampling_ten_rough,
    log_density_ten_smooth, log_density_ten_medium, log_density_ten_rough,
    sampling_five_smooth, sampling_five_medium, sampling_five_rough,
    log_density_five_smooth, log_density_five_medium, log_density_five_rough
)
from structural_distances import structural_hamming_distance

# ========================================
# SETTINGS & GRID CONFIGURATION
# ========================================
STRUCTURE_SIZES = [5, 10, 15]
DENSITY_LEVELS = ['smooth', 'medium', 'rough']
TRAIN_N_LIST = [200]
VALIDATION_N = 1000
NUM_FOLDS = 10

GRID_K_FOLD = [5, 10]          
GRID_PATIENCE = [0, 5]           
GRID_N_COMPONENTS = [10, 20]     
NUM_RANDOM_DAGS = 0              # Set to 0 or 1 to bypass random graphs

# Ground Truth Networks 
gt_net_5 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    arcs=[('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), ('D', pb.LinearGaussianCPDType()), ('E', pb.CKDEType())]
)

gt_net_10 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    arcs=[('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), ('D', pb.LinearGaussianCPDType()), ('E', pb.LinearGaussianCPDType()), ('F', pb.CKDEType()), ('G', pb.CKDEType()), ('H', pb.CKDEType()), ('I', pb.LinearGaussianCPDType()), ('J', pb.CKDEType())]
)

gt_net_15 = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
    arcs=[('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'), ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'), ('M', 'L'), ('N', 'M'), ('O', 'M')],
    node_types=[('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.LinearGaussianCPDType()), ('D', pb.CKDEType()), ('E', pb.CKDEType()), ('F', pb.CKDEType()), ('G', pb.CKDEType()), ('H', pb.CKDEType()), ('I', pb.CKDEType()), ('J', pb.LinearGaussianCPDType()), ('K', pb.CKDEType()), ('L', pb.CKDEType()), ('M', pb.CKDEType()), ('N', pb.LinearGaussianCPDType()), ('O', pb.CKDEType())]
)

ground_truth_networks = {5: gt_net_5, 10: gt_net_10, 15: gt_net_15}

densities_map = {
    5: {'smooth': (sampling_five_smooth, log_density_five_smooth), 'medium': (sampling_five_medium, log_density_five_medium), 'rough': (sampling_five_rough, log_density_five_rough)},
    10: {'smooth': (sampling_ten_smooth, log_density_ten_smooth), 'medium': (sampling_ten_medium, log_density_ten_medium), 'rough': (sampling_ten_rough, log_density_ten_rough)},
    15: {'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth), 'medium': (sampling_fifteen_medium, log_density_fifteen_medium), 'rough': (sampling_fifteen_rough, log_density_fifteen_rough)}
}

def generate_random_arcs(nodes, seed, density=0.3):
    random.seed(seed); perm = list(nodes); random.shuffle(perm); arcs = []
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if random.random() < density: arcs.append((perm[i], perm[j]))
    return arcs

def get_dpm_node_types_list(nodes, type_mode, seed):
    random.seed(seed)
    np_class = pb.CDPMType()
    gauss_class = pb.LinearGaussianCPDType()
    type_list = []
    for node in nodes:
        if type_mode == 'Gaussian': t = gauss_class
        elif type_mode == 'NonParametric': t = np_class
        elif type_mode == 'Mixed': t = gauss_class if random.random() < 0.5 else np_class
        type_list.append((node, t))
    return type_list

# ========================================
# MAIN EXPERIMENT LOOP
# ========================================
for structure_size in STRUCTURE_SIZES:
    for density_level in DENSITY_LEVELS:
        for train_N in TRAIN_N_LIST:
            
            sampling_func, log_density_func = densities_map[structure_size][density_level]
            gt_net = ground_truth_networks[structure_size]
            nodes = gt_net.nodes()
            gt_pdag = pb.Dag(nodes, gt_net.arcs()).to_pdag()
            
            experiment_results = []
            csv_path = f"resultados_structure_learning/grid_SPBN_only_{structure_size}N_{density_level}_{train_N}.csv"
            os.makedirs("resultados_structure_learning", exist_ok=True)
            
            operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
            hc = pb.GreedyHillClimbing()
            
            methods = ['SPBN_CAVI', 'SPBN_DPCAVI']
            
            for fold in range( NUM_FOLDS):
                print(f"\n>>> FOLD {fold+1}/{NUM_FOLDS} ({structure_size}N {density_level})")
                
                train_df = sampling_func(seed=fold, N=train_N)
                val_df = sampling_func(seed=1000 + fold, N=VALIDATION_N)
                true_slogl = float(np.sum(val_df.apply(log_density_func, axis=1).values))
                
                # Default to just the empty graph, using 'fold' as the base seed
                structural_bases = [('Empty', [], fold)]
                
                # Condition to bypass random graphs if value is 0 or 1
                if NUM_RANDOM_DAGS > 1:
                    for r_i in range(NUM_RANDOM_DAGS):
                        r_seed = fold * 1000 + r_i
                        structural_bases.append((f'Rand_{r_i+1}', generate_random_arcs(nodes, seed=r_seed), r_seed))
                
                for method in methods:
                    for (struct_label, arcs, struct_seed) in structural_bases:
                        
                        for t_mode in ['Gaussian', 'NonParametric']:
                            # Simplified deterministic seed for the types
                            mix_seed = struct_seed + hash(t_mode) % 10000
                            
                            for k_cv in GRID_K_FOLD:
                                for patience in GRID_PATIENCE:
                                    for n_comp in GRID_N_COMPONENTS:
                                        
                                        run_desc = f"{method}|{struct_label}|{t_mode}|k{k_cv}|p{patience}|c{n_comp}"
                                        score_obj = pb.ValidatedLikelihood(train_df, seed=10, k=k_cv)
                                        
                                        t0 = time.time()
                                        try:
                                            # Using the base reference type assignment
                                            init_types = get_dpm_node_types_list(nodes, t_mode, seed=mix_seed)
                                            current_start = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=init_types)
                                            
                                            # Configure the specific arguments for this grid step
                                            dpm_args = {}
                                            for node_name, cpd_type in init_types:
                                                if isinstance(cpd_type, pb.CDPMType):
                                                    if method == 'SPBN_CAVI':
                                                        dpm_args[node_name] = pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp))
                                                    elif method == 'SPBN_DPCAVI':
                                                        dpm_args[node_name] = pb.Kwargs(inference_method=pb.DPCAVI(n_components=n_comp))
                                            
                                            # Estimate structure using base types
                                            est_bn = hc.estimate(operators=operators, score=score_obj, start=current_start, epsilon=0.01, patience=patience)
                                            
                                            # Apply grid arguments during final parameter fitting
                                            if dpm_args:
                                                est_bn.fit(train_df, pb.Arguments(dpm_args))
                                            else:
                                                est_bn.fit(train_df)
                                            
                                            elapsed = time.time() - t0
                                            val_slogl = float(est_bn.slogl(val_df))
                                            est_pdag = pb.Dag(est_bn.nodes(), est_bn.arcs()).to_pdag()
                                            shd_val = structural_hamming_distance(est_pdag, gt_pdag)
                                            
                                            experiment_results.append({
                                                'fold': fold + 1, 'method': method, 'init_struct': struct_label,
                                                'init_types': t_mode, 'k_fold': k_cv, 'patience': patience,
                                                'n_components': n_comp, 'shd': shd_val, 'slogl': val_slogl,
                                                'abs_slogl_err': abs(val_slogl - true_slogl), 'time': elapsed,
                                                'n_edges_final': est_bn.num_arcs(), 'true_slogl': true_slogl
                                            })
                                            
                                            del est_bn, score_obj, current_start
                                            gc.collect() 
                                            
                                        except Exception as e:
                                            print(f"    [ERR] {run_desc}: {e}")
                                            if 'est_bn' in locals(): del est_bn
                                            if 'score_obj' in locals(): del score_obj
                                            gc.collect()
                                        
                                        df_res = pd.DataFrame(experiment_results)
                                        df_res['config_id'] = (df_res['method'] + "_" + df_res['init_struct'] + "_" + df_res['init_types'] + "_k" + df_res['k_fold'].astype(str) + "_p" + df_res['patience'].astype(str) + "_c" + df_res['n_components'].astype(str))
                                        df_res.to_csv(csv_path, index=False)

print("\n🎉 SPBN STRUCTURE LEARNING GRID COMPLETED!")