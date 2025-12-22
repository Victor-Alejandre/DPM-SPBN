import os
# Force single threading for linear algebra libraries to avoid overhead in small models
os.environ["OMP_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pybnesian as pb
import networkx as nx
import itertools
import copy
import time
import traceback
from sklearn.model_selection import KFold

# ==============================================================================
# 1. SETTINGS & GROUND TRUTH
# ==============================================================================
NODES = ['A', 'B', 'C', 'D']
GT_ARCS = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')]

TRAIN_N = 200    # Task A Training
VAL_N = 1000      # Task A Validation
CV_N = 1000     # Task B Self-Consistency Data Size
K_FOLDS = 5       # K-Fold CV

# --- Ground Truth Data Samplers (Fixed World) ---
def sample_gt_all_np(seed, N=100):
    np.random.seed(seed)
    data = np.zeros((N, 4))
    for i in range(N):
        data[i,0] = np.random.normal(-2,1) if np.random.rand()<0.5 else np.random.normal(2,1)
        data[i,1] = 0.5*data[i,0]**2 + np.random.normal(0,0.5)
        data[i,2] = np.sin(data[i,0]*1.5) + np.random.normal(0,0.2)
        data[i,3] = (3 if (data[i,1]>2)^(data[i,2]>0) else -3) + np.random.normal(0,0.5)
    return pd.DataFrame(data, columns=NODES)

def sample_gt_1g_3np(seed, N=100):
    np.random.seed(seed)
    data = np.zeros((N, 4))
    for i in range(N):
        data[i,0] = np.random.normal(0,2)
        data[i,1] = 0.5*data[i,0]**2 + np.random.normal(0,1)
        data[i,2] = 2/(1+np.exp(-data[i,0])) + np.random.normal(0,0.2)
        data[i,3] = data[i,1]*data[i,2] + np.random.normal(0,1)
    return pd.DataFrame(data, columns=NODES)

def sample_gt_2g_2np(seed, N=100):
    np.random.seed(seed)
    data = np.zeros((N, 4))
    for i in range(N):
        data[i,0] = np.random.normal(0,2)
        data[i,1] = 0.8*data[i,0] + np.random.normal(0,1)
        data[i,2] = np.sin(data[i,0]) + np.random.normal(0,0.2)
        data[i,3] = (data[i,2]+1 if data[i,1]>0 else -data[i,2]-1) + np.random.normal(0,0.5)
    return pd.DataFrame(data, columns=NODES)

# ==============================================================================
# 2. DYNAMIC DATA GENERATOR (Task B)
# ==============================================================================
def generate_data_from_structure(N, nodes, arcs, node_types_list, seed=None):
    if seed is not None: np.random.seed(seed)
    
    # Check for cycles manually to be safe, though input should be DAG
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(arcs)
    try: topo = list(nx.topological_sort(G))
    except: topo = nodes # Cycle fallback (should not happen with check_is_dag)
    
    type_dict = dict(node_types_list)
    df = pd.DataFrame(index=range(N), columns=nodes)
    
    for node in topo:
        parents = list(G.predecessors(node))
        ntype = type_dict[node]
        
        # ROOT NODE
        if not parents:
            if isinstance(ntype, pb.LinearGaussianCPDType):
                df[node] = np.random.normal(0, 1.5, size=N)
            else:
                df[node] = np.where(np.random.rand(N)<0.5, np.random.normal(-2,1,N), np.random.normal(2,1,N))
        
        # CHILD NODE
        else:
            p_vals = df[parents].values
            if isinstance(ntype, pb.LinearGaussianCPDType):
                w = np.ones(len(parents)) / np.sqrt(len(parents))
                df[node] = np.dot(p_vals, w) + np.random.normal(0, 1, N)
            else:
                val = np.sin(p_vals[:,0]) 
                if len(parents) > 1: val += 0.5 * p_vals[:,1]**2
                if len(parents) > 2: val += 0.2 * p_vals[:,0]*p_vals[:,1]
                df[node] = val + np.random.normal(0, 0.5, N)
    return df

# ==============================================================================
# 3. FITTERS AND SCORERS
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
    except Exception as e:
        print("\n[fit_and_score] ERROR while fitting/scoring")
        print(f"  Method: {method}")
        try:
            print(f"  Arcs: {arcs}")
        except Exception:
            pass
        try:
            printable_types = [(n, type(t).__name__) for n, t in types]
            print(f"  Types: {printable_types}")
        except Exception:
            pass
        try:
            print(f"  Train shape: {getattr(df_train, 'shape', None)}  Test shape: {getattr(df_test, 'shape', None)}")
        except Exception:
            pass
        print("  Traceback:")
        print(traceback.format_exc())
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
    if valid == 0:
        print("   Warning: No valid folds in CV scoring!")
        print(f"     Method: {method}, Arcs: {arcs}, Types: {types}")
    return total if valid > 0 else -1e9

def check_is_dag(nodes, arcs):
    """Crash-proof DAG check using NetworkX"""
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(arcs)
    return nx.is_directed_acyclic_graph(G)

def get_adjacents(nodes, arcs):
    """Structural neighbors: Add/Delete/Reverse edges"""
    adj = []
    curr_set = set(arcs)
    possible = set(itertools.permutations(nodes, 2))
    
    # Add Edge
    for a in possible - curr_set:
        new_a = list(curr_set | {a})
        if check_is_dag(nodes, new_a): 
            adj.append(new_a)
    # Delete Edge
    for a in curr_set:
        adj.append(list(curr_set - {a}))
    # Reverse Edge
    for u,v in curr_set:
        temp = curr_set - {(u,v)}
        if (v,u) not in temp:
            new_a = list(temp | {(v,u)})
            if check_is_dag(nodes, new_a): 
                adj.append(new_a)
    return adj

def get_type_adjacents(current_types):
    """
    Type neighbors: Flip type of exactly one node.
    Swaps between LinearGaussianCPDType and CKDEType.
    """
    adj = []
    for i, (node, t) in enumerate(current_types):
        new_types = list(current_types) # Shallow copy is enough for the list structure
        
        # Flip logic: If Linear -> CKDE, if CKDE -> Linear
        if isinstance(t, pb.LinearGaussianCPDType):
            new_t = pb.CKDEType()
        else:
            new_t = pb.LinearGaussianCPDType()
            
        new_types[i] = (node, new_t)
        adj.append(new_types)
    return adj

# ==============================================================================
# 4. MAIN LOOP (OPTIMIZED & DECOUPLED)
# ==============================================================================
def run_experiment():
    print(f"{'='*80}\nFULL EXPERIMENT: 543 DAGS (Structure + Type Neighbors)\n{'='*80}")
    
    # --- CONFIGURATIONS (For Task A: Validity) ---
    configs = {
        '1_All_NP': {'sampler': sample_gt_all_np, 'types': [(n, pb.CKDEType()) for n in NODES]},
        '2_1G_3NP': {'sampler': sample_gt_1g_3np, 'types': [('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), ('D', pb.CKDEType())]},
        '3_2G_2NP': {'sampler': sample_gt_2g_2np, 'types': [('A', pb.LinearGaussianCPDType()), ('B', pb.LinearGaussianCPDType()), ('C', pb.CKDEType()), ('D', pb.CKDEType())]}
    }
    
    # --- TASK B STANDARD TYPES ---
    # We use "All Non-Parametric" as the starting point for checking identifiability
    TASK_B_TYPES = [(n, pb.CKDEType()) for n in NODES]
    
    methods = ['NR', 'UCV', 'DPM']
    
    # --- 1. Generate All DAGs ---
    possible = list(itertools.permutations(NODES, 2))
    all_dags = []
    for i in range(len(possible)+1):
        for sub in itertools.combinations(possible, i):
            if check_is_dag(NODES, list(sub)):
                all_dags.append(list(sub))
            
    # --- 2. Pre-compute TASK A Data & GT Scores ---
    print(">>> Pre-computing Task A Baselines...")
    task_a_data = {}
    for cfg_name, cfg in configs.items():
        df_train_A = cfg['sampler'](seed=1, N=TRAIN_N)
        df_val_A = cfg['sampler'](seed=2, N=VAL_N)
        gt_scores = {}
        for method in methods:
            gt_scores[method] = fit_and_score(method, NODES, GT_ARCS, cfg['types'], df_train_A, df_val_A)
        task_a_data[cfg_name] = {'train': df_train_A, 'val': df_val_A, 'ref_scores': gt_scores}
    print("    Done.\n")

    results = []
    start_time = time.time()
    
    # --- MAIN LOOP: ITERATE DAGS ---
    for i, arcs in enumerate(all_dags):
        
        # 1. STRUCTURAL & TYPE NEIGHBORS PREP
        # A. Structural Neighbors (Change arcs, keep types fixed)
        adjacents_struct = get_adjacents(NODES, arcs)
        
        # B. Type Neighbors (Keep arcs fixed, change types)
        # Note: We generate these based on the current TASK_B_TYPES (All CKDE)
        adjacents_types = get_type_adjacents(TASK_B_TYPES)
        
        # 2. RUN TASK B (IDENTIFIABILITY) - ONCE PER DAG
        task_b_results = {}
        
        # Generate 'Self' data using the Standard Types (All NP)
        df_self_b = generate_data_from_structure(CV_N, NODES, arcs, TASK_B_TYPES, seed=i)
        
        for method in methods:
            # Score Self
            score_self = compute_cv_score(method, NODES, arcs, TASK_B_TYPES, df_self_b, K_FOLDS)
            better_neighbors_count = 0
            
            if score_self > -1e8:
                # Check Structural Neighbors
                for adj_arcs in adjacents_struct:
                    adj_score = compute_cv_score(method, NODES, adj_arcs, TASK_B_TYPES, df_self_b, K_FOLDS)
                    if adj_score > score_self:
                        better_neighbors_count += 1

                # Check Type Neighbors (NEW LOGIC)
                # We test the current structure with slightly different node types
                for adj_type_config in adjacents_types:
                    adj_score = compute_cv_score(method, NODES, arcs, adj_type_config, df_self_b, K_FOLDS)
                    if adj_score > score_self:
                        better_neighbors_count += 1
            
            task_b_results[method] = {
                'score_self': score_self,
                'better_neighbors': better_neighbors_count,
                'is_local_max': (better_neighbors_count == 0)
            }
            
        # 3. RUN TASK A (VALIDITY) - ITERATE CONFIGS
        for cfg_name, cfg in configs.items():
            
            df_train_A = task_a_data[cfg_name]['train']
            df_val_A = task_a_data[cfg_name]['val']
            
            for method in methods:
                gt_score_A = task_a_data[cfg_name]['ref_scores'][method]
                b_res = task_b_results[method] 
                
                score_A = fit_and_score(method, NODES, arcs, cfg['types'], df_train_A, df_val_A)
                
                results.append({
                    'DAG_ID': i,
                    'Config': cfg_name,
                    'Method': method,
                    'Num_Edges': len(arcs),
                    'Is_GT_Structure': (set(arcs) == set(GT_ARCS)),
                    
                    'TaskA_Score': score_A,
                    'TaskA_GT_Ref_Score': gt_score_A,
                    'TaskA_Better_Than_GT': (score_A > gt_score_A),
                    
                    'TaskB_Self_Score': b_res['score_self'],
                    'TaskB_Better_Neighbors_Count': b_res['better_neighbors'],
                    'TaskB_Is_Local_Max': b_res['is_local_max']
                })
        
        if i % 20 == 0:
            print(f"   Processed {i}/{len(all_dags)} DAGs... (Elapsed: {time.time()-start_time:.1f}s)")

    # ==============================================================================
    # 5. SUMMARY
    # ==============================================================================
    df_res = pd.DataFrame(results)

    # build output filename including number of features (f), folds and n_train
    n_features = len(NODES)
    out_fname = f"results_optimized_v4_types_folds{K_FOLDS}_ntrain{TRAIN_N}.csv"
    df_res.to_csv(out_fname, index=False)

    print_detailed_summary(df_res, out_fname)

def print_detailed_summary(df, out_fname=None):
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    print(f"\n{'='*80}\nSUMMARY REPORT\n{'='*80}")
    
    print("\n>>> TASK A: Comparison against Ground Truth (GT)")
    summary_A = df.groupby(['Config', 'Method']).agg(
        Count_Better_Than_GT=('TaskA_Better_Than_GT', 'sum'),
        Total_DAGs=('DAG_ID', 'count')
    )
    summary_A['%_Better_Than_GT'] = (summary_A['Count_Better_Than_GT'] / summary_A['Total_DAGs'] * 100).round(2)
    print(summary_A)

    print("\n>>> TASK B: Identifiability (Standard NP Assumption)")
    first_cfg = df['Config'].unique()[0]
    df_subset = df[df['Config'] == first_cfg]
    
    summary_B = df_subset.groupby(['Method']).agg(
        Count_Local_Maxima=('TaskB_Is_Local_Max', 'sum'),
        Avg_Better_Neighbors=('TaskB_Better_Neighbors_Count', 'mean')
    )
    summary_B['%_Identifiable'] = (summary_B['Count_Local_Maxima'] / 543 * 100).round(2)
    print(summary_B)

    print("\n>>> GT Structure Check (Task B)")
    print(df[(df['Is_GT_Structure']==True) & (df['Config']==first_cfg)][['Method', 'TaskB_Is_Local_Max']])

    if out_fname is not None:
        print(f"\nFull details saved to '{out_fname}'")
    else:
        print("\nFull details saved to 'results_optimized_v4_types.csv'")

if __name__ == "__main__":
    run_experiment()