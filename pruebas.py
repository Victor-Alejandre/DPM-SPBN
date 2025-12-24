import os
# Force single threading for linear algebra libraries
os.environ["OMP_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pybnesian as pb
import networkx as nx
import itertools
import time
from sklearn.model_selection import KFold

# ==============================================================================
# 1. SETTINGS & CONSTANTS
# ==============================================================================
NODES = ['A', 'B', 'C', 'D']

# --- New Ground Truth Structures for Task A ---
GT_STRUCTS = {
    'Diamond': [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')],
    'Chain':   [('A', 'B'), ('B', 'C'), ('C', 'D')],
    'Collider': [('A', 'C'), ('B', 'C'), ('C', 'D')] # A and B collide at C
}

TRAIN_N = 9000    # Task A Training
VAL_N = 1000      # Task A Validation
CV_N = 10000       # Task B Data Size (Reduced slightly to account for 4x compute load)
K_FOLDS = 5       

# ==============================================================================
# 2. ADVANCED DATA GENERATOR (Smooth vs Rough/GMM)
# ==============================================================================
def sample_gmm_noise(N, mode='smooth'):
    """
    Generates noise. 
    Smooth = Standard Gaussian.
    Rough = Gaussian Mixture (Multimodal/Skewed).
    """
    if mode == 'smooth':
        return np.random.normal(0, 1, N)
    else: # Rough: Mixture of 2 Gaussians to create bimodal noise
        weights = [0.6, 0.4]
        means = [-1, 2]
        stds = [0.5, 0.8]
        # Assign component per sample
        components = np.random.choice(len(weights), size=N, p=weights)
        noise = np.zeros(N)
        for c in range(len(weights)):
            mask = (components == c)
            noise[mask] = np.random.normal(means[c], stds[c], size=mask.sum())
        return noise

def get_functional_value(parents_data, mode='smooth'):
    """
    Computes f(Parents).
    Smooth = Low freq sin, linear, sigmoid.
    Rough = High freq sin, squared interactions, step-like behavior.
    """
    N, D = parents_data.shape
    val = np.zeros(N)
    
    # 1 Parent
    if D == 1:
        p = parents_data[:, 0]
        if mode == 'smooth':
            val = np.sin(p) * 2
        else:
            # High freq + absolute value (sharp turns)
            val = np.sin(p * 4) + np.abs(p)
            
    # 2 Parents
    elif D == 2:
        p1, p2 = parents_data[:, 0], parents_data[:, 1]
        if mode == 'smooth':
            val = 0.5 * p1 + 0.5 * np.tanh(p2)
        else:
            # Interaction + Discontinuous logic simulation
            val = np.cos(p1 * p2) + (p1**2 * np.sign(p2))
            
    # 3+ Parents
    else:
        # Linear combination for base
        w = np.random.uniform(-1, 1, D)
        linear = np.dot(parents_data, w)
        if mode == 'smooth':
            val = np.arctan(linear)
        else:
            val = np.sin(linear * 3) + np.where(linear > 0, 1.0, -1.0)
            
    return val

def generate_dynamic_data(N, nodes, arcs, node_types_list, density_mode='smooth', seed=None):
    """
    Universal Data Generator.
    - density_mode: 'smooth' (Unimodal/Simple) or 'rough' (GMM/Complex).
    - node_types_list: Determines if we treat it as Linear Gaussian or Non-Parametric.
    """
    if seed is not None: np.random.seed(seed)
    
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(arcs)
    try: topo = list(nx.topological_sort(G))
    except: topo = nodes 
    
    type_dict = dict(node_types_list)
    df = pd.DataFrame(index=range(N), columns=nodes)
    
    for node in topo:
        parents = list(G.predecessors(node))
        ntype = type_dict[node]
        
        # --- ROOT NODE ---
        if not parents:
            if isinstance(ntype, pb.LinearGaussianCPDType):
                df[node] = np.random.normal(0, 1.5, size=N)
            else:
                if density_mode == 'smooth':
                    # Simple wide gaussian
                    df[node] = np.random.normal(0, 2, N)
                else:
                    # GMM for Root (Rough)
                    df[node] = sample_gmm_noise(N, mode='rough')
        
        # --- CHILD NODE ---
        else:
            p_vals = df[parents].values
            
            # If Model expects Linear Gaussian, we generate Linear Gaussian data
            # regardless of 'smooth/rough' to ensure the type definition holds,
            # BUT we add 'rough' noise if requested to test robustness.
            if isinstance(ntype, pb.LinearGaussianCPDType):
                # Standard Linear Regression generation
                coeffs = np.random.uniform(-1.5, 1.5, size=len(parents))
                lin_mu = np.dot(p_vals, coeffs)
                noise = np.random.normal(0, 1, N) # LG assumes Normal noise
                df[node] = lin_mu + noise
            
            # If Non-Parametric (CKDE), we go wild based on density_mode
            else:
                func_val = get_functional_value(p_vals, mode=density_mode)
                noise = sample_gmm_noise(N, mode=density_mode)
                df[node] = func_val + noise

    return df

# ==============================================================================
# 3. HELPER FUNCTIONS (Scoring, DAG checks, Neighbors)
# ==============================================================================
def get_dpm_types(node_types):
    new_types = []
    for n, t in node_types:
        if isinstance(t, pb.CKDEType): new_types.append((n, pb.CDPMType()))
        else: new_types.append((n, t))
    return new_types

def fit_and_score(method, nodes, arcs, types, df_train, df_test):
    try:
        if method == 'DPM':
            dpm_types = get_dpm_types(types)
            bn = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=dpm_types)
            bn.fit(df_train)
            return bn.slogl(df_test)
        elif method == 'UCV':
            bn = pb.SemiparametricBN(nodes, arcs=arcs, node_types=types)
            bn.fit_wbm(df_train, m_bselector=pb.UCV()) 
            return bn.slogl(df_test)
        else: # NR
            bn = pb.SemiparametricBN(nodes, arcs=arcs, node_types=types)
            bn.fit(df_train)
            return bn.slogl(df_test)
    except:
        return -1e9

def compute_cv_score(method, nodes, arcs, types, data, k):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    total = 0; valid = 0
    for train_ix, test_ix in kf.split(data):
        score = fit_and_score(method, nodes, arcs, types, 
                              data.iloc[train_ix].reset_index(drop=True),
                              data.iloc[test_ix].reset_index(drop=True))
        if score > -1e8:
            total += score
            valid += 1
    return total if valid > 0 else -1e9

def check_is_dag(nodes, arcs):
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(arcs)
    return nx.is_directed_acyclic_graph(G)

def get_adjacents(nodes, arcs):
    adj = []
    curr_set = set(arcs)
    possible = set(itertools.permutations(nodes, 2))
    # Add
    for a in possible - curr_set:
        new_a = list(curr_set | {a})
        if check_is_dag(nodes, new_a): adj.append(new_a)
    # Delete
    for a in curr_set: adj.append(list(curr_set - {a}))
    # Reverse
    for u,v in curr_set:
        temp = curr_set - {(u,v)}
        if (v,u) not in temp:
            new_a = list(temp | {(v,u)})
            if check_is_dag(nodes, new_a): adj.append(new_a)
    return adj

def get_type_adjacents(current_types):
    adj = []
    for i, (node, t) in enumerate(current_types):
        new_types = list(current_types)
        if isinstance(t, pb.LinearGaussianCPDType): new_t = pb.CKDEType()
        else: new_t = pb.LinearGaussianCPDType()
        new_types[i] = (node, new_t)
        adj.append(new_types)
    return adj

# ==============================================================================
# 4. CONFIGURATION SETUP
# ==============================================================================
# --- Task A: Configurations (Structure + Density) ---
# We create Smooth and Rough versions for each GT Structure
TASK_A_CONFIGS = {}
for name, arcs in GT_STRUCTS.items():
    # 1. Smooth Version (All CKDE to allow capture)
    TASK_A_CONFIGS[f"{name}_Smooth"] = {
        'arcs': arcs, 'density': 'smooth', 'types': [(n, pb.CKDEType()) for n in NODES]
    }
    # 2. Rough Version
    TASK_A_CONFIGS[f"{name}_Rough"] = {
        'arcs': arcs, 'density': 'rough', 'types': [(n, pb.CKDEType()) for n in NODES]
    }

# --- Task B: Type Assumption Variants ---
# Variant 1: All CKDE
TYPES_ALL_CKDE = [(n, pb.CKDEType()) for n in NODES]
# Variant 2: Mixed (2 Gaussians, 2 CKDE) - Fixed assignment for consistency
# Sorted nodes: A, B (Linear) | C, D (CKDE)
TYPES_MIXED = [
    ('A', pb.LinearGaussianCPDType()), ('B', pb.LinearGaussianCPDType()),
    ('C', pb.CKDEType()), ('D', pb.CKDEType())
]

TASK_B_TYPE_VARIANTS = {
    'All_CKDE': TYPES_ALL_CKDE,
    'Mixed_2G_2NP': TYPES_MIXED
}
DENSITY_MODES = ['smooth', 'rough']
METHODS = ['NR', 'UCV', 'DPM']

# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
def run_experiment():
    print(f"{'='*80}\nEXPANDED EXPERIMENT: Multi-Structure, Multi-Density, Multi-Type\n{'='*80}")
    
    # --- 1. Generate All DAGs ---
    possible = list(itertools.permutations(NODES, 2))
    all_dags = []
    for i in range(len(possible)+1):
        for sub in itertools.combinations(possible, i):
            if check_is_dag(NODES, list(sub)):
                all_dags.append(list(sub))
    print(f"Total DAGs to process: {len(all_dags)}")
    
    # --- 2. Pre-compute TASK A Baselines (Ground Truths) ---
    print(">>> Pre-computing Task A Baselines (GT Training)...")
    task_a_data = {}
    
    for cfg_name, cfg in TASK_A_CONFIGS.items():
        # Generate Training Data for this GT
        df_train = generate_dynamic_data(TRAIN_N, NODES, cfg['arcs'], cfg['types'], 
                                         density_mode=cfg['density'], seed=10)
        df_val = generate_dynamic_data(VAL_N, NODES, cfg['arcs'], cfg['types'], 
                                       density_mode=cfg['density'], seed=20)
        
        # Train GT models
        gt_scores = {}
        for method in METHODS:
            gt_scores[method] = fit_and_score(method, NODES, cfg['arcs'], cfg['types'], df_train, df_val)
            
        task_a_data[cfg_name] = {
            'train': df_train, 'val': df_val, 'ref_scores': gt_scores, 
            'gt_arcs': cfg['arcs']
        }
    print("    Done.\n")

    results = []
    start_time = time.time()
    
    # Construct automated filename
    modes_str = "-".join(DENSITY_MODES)
    types_str = "-".join(list(TASK_B_TYPE_VARIANTS.keys()))
    fname = f"results_expanded_modes-{modes_str}_types-{types_str}_folds{K_FOLDS}_{TRAIN_N}.csv"
    
    # --- MAIN LOOP ---
    # Hierarchy: DAG -> Density Mode -> Type Assumption -> Method
    
    count = 0
    total_iters = len(all_dags) * len(DENSITY_MODES) * len(TASK_B_TYPE_VARIANTS)
    
    for i, arcs in enumerate(all_dags):
        
        # Pre-calc structural neighbors
        adjacents_struct = get_adjacents(NODES, arcs)
        
        for dens_mode in DENSITY_MODES:
            for type_var_name, current_types in TASK_B_TYPE_VARIANTS.items():
                
                # Update progress
                count += 1
                if count % 100 == 0:
                    print(f"   Processed {count}/{total_iters} scenarios... ({time.time()-start_time:.0f}s)")

                # --- TASK B: LOCAL IDENTIFIABILITY ---
                
                # 1. Generate Self Data (The "Hypothetical Truth" for Task B)
                # Note: We use the current DAG (arcs) and current assumptions (types) 
                # to generate data, then see if we can recover/identify it.
                df_b = generate_dynamic_data(CV_N, NODES, arcs, current_types, 
                                             density_mode=dens_mode, seed=i)
                
                # Pre-calc Type Neighbors for this specific type configuration
                adjacents_types = get_type_adjacents(current_types)
                
                task_b_res = {} # Store per method
                
                for method in METHODS:
                    # Score Self
                    score_self = compute_cv_score(method, NODES, arcs, current_types, df_b, K_FOLDS)
                    better_neighbors = 0
                    
                    if score_self > -1e8:
                        # Check Structural Neighbors
                        for adj_arcs in adjacents_struct:
                            if compute_cv_score(method, NODES, adj_arcs, current_types, df_b, K_FOLDS) > score_self:
                                better_neighbors += 1
                        
                        # Check Type Neighbors
                        for adj_types in adjacents_types:
                            if compute_cv_score(method, NODES, arcs, adj_types, df_b, K_FOLDS) > score_self:
                                better_neighbors += 1
                    
                    task_b_res[method] = {
                        'score': score_self,
                        'better_neighbors': better_neighbors,
                        'is_local_max': (better_neighbors == 0) and (score_self > -1e8)
                    }

                # --- TASK A: GLOBAL VALIDITY CHECK ---
                # Compare this specific DAG structure against the Ground Truths defined in Task A
                # We check this DAG using the parameters defined in Task A configs (usually All CKDE)
                
                task_a_entries = {}
                for gt_name, gt_data in task_a_data.items():
                    # Only compare if the density modes match (apples to apples)
                    # i.e., If we are in 'smooth' loop, compare to 'Diamond_Smooth' GT.
                    if gt_data['gt_arcs'] == arcs: is_gt = True
                    else: is_gt = False
                    
                    # We only perform Task A scoring if the density mode matches the GT's density mode
                    # This reduces redundant computation.
                    if gt_name.endswith(dens_mode.capitalize()): # e.g. "Smooth" matches "smooth"
                        
                        gt_types = TASK_A_CONFIGS[gt_name]['types']
                        
                        for method in METHODS:
                            # Train this DAG on Task A Data
                            score_A = fit_and_score(method, NODES, arcs, gt_types, 
                                                    gt_data['train'], gt_data['val'])
                            
                            key = f"{gt_name}_{method}"
                            task_a_entries[key] = {
                                'score': score_A,
                                'ref': gt_data['ref_scores'][method],
                                'better_than_gt': score_A > gt_data['ref_scores'][method],
                                'is_gt_struct': (set(arcs) == set(gt_data['gt_arcs']))
                            }

                # --- RECORD RESULTS ---
                # We flatten the data structure for CSV
                row = {
                    'DAG_ID': i,
                    'Num_Edges': len(arcs),
                    'Density_Mode': dens_mode,
                    'Type_Variant': type_var_name,
                }
                
                # Add Task B Cols
                for m in METHODS:
                    row[f'TaskB_{m}_Score'] = task_b_res[m]['score']
                    row[f'TaskB_{m}_LocalMax'] = task_b_res[m]['is_local_max']
                    row[f'TaskB_{m}_BetterNeighbors'] = task_b_res[m]['better_neighbors']
                
                # Add Task A Cols (Dynamically based on matched GTs)
                for key, val in task_a_entries.items():
                    # key looks like "Diamond_Smooth_NR"
                    row[f'TaskA_{key}_BetterGT'] = val['better_than_gt']
                    row[f'TaskA_{key}_IsGT'] = val['is_gt_struct']

                results.append(row)

                # Save results incrementally to avoid losing data if execution fails
                pd.DataFrame(results).to_csv(fname, index=False)

    # ==============================================================================
    # 6. SAVING & SUMMARY
    # ==============================================================================
    df_res = pd.DataFrame(results)
    
    print(f"\nSaving results to: {fname}")
    df_res.to_csv(fname, index=False)
    
    # Quick Summary Print
    print("\n--- QUICK SUMMARY ---")
    print(f"Total Rows: {len(df_res)}")
    print("Identifiability (Task B - Local Maxima %):")
    print(df_res.groupby(['Density_Mode', 'Type_Variant'])[[f'TaskB_{m}_LocalMax' for m in METHODS]].mean())

if __name__ == "__main__":
    run_experiment()