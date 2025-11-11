import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import pandas as pd
import pybnesian as pb
import time
import numpy as np
import math
import scipy
import scipy.stats
from concurrent.futures import ThreadPoolExecutor
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

# ========================================
# CRASH-PROOF MATPLOTLIB SETUP
# ========================================
import matplotlib
matplotlib.use('Agg')  # NO GUI, NO CRASHES!
import matplotlib.pyplot as plt
plt.ioff()  # Extra safety
matplotlib.pyplot.close('all')  # Clear any figures

# Import sampling and log density functions from the densities module
from densities import (
    sampling_fifteen_smooth, sampling_fifteen_medium, sampling_fifteen_rough,
    log_density_fifteen_smooth, log_density_fifteen_medium, log_density_fifteen_rough,
    sampling_ten_smooth, sampling_ten_medium, sampling_ten_rough,
    log_density_ten_smooth, log_density_ten_medium, log_density_ten_rough,
    sampling_five_smooth, sampling_five_medium, sampling_five_rough,
    log_density_five_smooth, log_density_five_medium, log_density_five_rough
)

# Import the structural_hamming_distance function for comparing network structures
from structural_distances import structural_hamming_distance

import copy
from collections import deque
from dpm_spbn import BayesianNetwork, _cross_val_mean_test_ll, hill_climbing_validation

try:
    import seaborn as sns
    _HAS_SNS = True
except ImportError:
    _HAS_SNS = False

# Define the ground truth Bayesian network with 15 nodes
ground_truth_network_fifteen = pb.SemiparametricBN(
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

# Define two initial Bayesian networks for the 15-node network for the initialization of the Hill Climbing algorithm
G_0_fifteen = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
    node_types=[('A', pb.LinearGaussianCPDType())] * 15
)
G_1_fifteen = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
    node_types=[('A', pb.CKDEType())] * 15
)

# Define the ground truth Bayesian network with 10 nodes
ground_truth_network_ten = pb.SemiparametricBN(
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

# Define two initial Bayesian networks for the 10-node network for the initialization of the Hill Climbing algorithm
G_0_ten = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    node_types=[('A', pb.LinearGaussianCPDType())] * 10
)
G_1_ten = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    node_types=[('A', pb.CKDEType())] * 10
)

# Define the ground truth Bayesian network with 5 nodes
ground_truth_network_five = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    arcs=[('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
    node_types=[
        ('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()),
        ('D', pb.LinearGaussianCPDType()), ('E', pb.CKDEType())
    ]
)

# Define two initial Bayesian networks for the 5-node network for the initialization of the Hill Climbing algorithm
G_0_five = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    node_types=[('A', pb.LinearGaussianCPDType())] * 5
)
G_1_five = pb.SemiparametricBN(
    ['A', 'B', 'C', 'D', 'E'],
    node_types=[('A', pb.CKDEType())] * 5
)

# Dictionaries for easy access
ground_truth_networks = {
    5: ground_truth_network_five,
    10: ground_truth_network_ten,
    15: ground_truth_network_fifteen
}

G_0_dict = {
    5: G_0_five,
    10: G_0_ten,
    15: G_0_fifteen
}

G_1_dict = {
    5: G_1_five,
    10: G_1_ten,
    15: G_1_fifteen
}

# Define densities mapping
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

# Define structures for 5, 10, 15 nodes
structures = {
    5: {
        'nodes': ['A', 'B', 'C', 'D', 'E'],
        'arcs': [('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
        'node_types_pb': {
            'A': pb.LinearGaussianCPDType(),
            'B': pb.CKDEType(),
            'C': pb.CKDEType(),
            'D': pb.LinearGaussianCPDType(),
            'E': pb.CKDEType()
        },
        'cpd_types_dpm': {
            'A': 'linear_gaussian',
            'B': 'dpm',
            'C': 'dpm',
            'D': 'linear_gaussian',
            'E': 'dpm'
        }
    },
    10: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
        'arcs': [('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')],
        'node_types_pb': {
            'A': pb.LinearGaussianCPDType(),
            'B': pb.CKDEType(),
            'C': pb.CKDEType(),
            'D': pb.LinearGaussianCPDType(),
            'E': pb.LinearGaussianCPDType(),
            'F': pb.CKDEType(),
            'G': pb.CKDEType(),
            'H': pb.CKDEType(),
            'I': pb.LinearGaussianCPDType(),
            'J': pb.CKDEType()
        },
        'cpd_types_dpm': {
            'A': 'linear_gaussian',
            'B': 'dpm',
            'C': 'dpm',
            'D': 'linear_gaussian',
            'E': 'linear_gaussian',
            'F': 'dpm',
            'G': 'dpm',
            'H': 'dpm',
            'I': 'linear_gaussian',
            'J': 'dpm'
        }
    },
    15: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
        'arcs': [('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'),
                 ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'),
                 ('M', 'L'), ('N', 'M'), ('O', 'M')],
        'node_types_pb': {
            'A': pb.LinearGaussianCPDType(),
            'B': pb.CKDEType(),
            'C': pb.LinearGaussianCPDType(),
            'D': pb.CKDEType(),
            'E': pb.CKDEType(),
            'F': pb.CKDEType(),
            'G': pb.CKDEType(),
            'H': pb.CKDEType(),
            'I': pb.CKDEType(),
            'J': pb.LinearGaussianCPDType(),
            'K': pb.CKDEType(),
            'L': pb.CKDEType(),
            'M': pb.CKDEType(),
            'N': pb.LinearGaussianCPDType(),
            'O': pb.CKDEType()
        },
        'cpd_types_dpm': {
            'A': 'linear_gaussian',
            'B': 'dpm',
            'C': 'linear_gaussian',
            'D': 'dpm',
            'E': 'dpm',
            'F': 'dpm',
            'G': 'dpm',
            'H': 'dpm',
            'I': 'dpm',
            'J': 'linear_gaussian',
            'K': 'dpm',
            'L': 'dpm',
            'M': 'dpm',
            'N': 'linear_gaussian',
            'O': 'dpm'
        }
    }
}

# Configurable parameters (you can change these)
structure_sizes = [5]  # Select structures to run
density_levels = ['smooth']  # Select densities to run 'smooth', 'medium', 'rough'
train_N_list = [200]
validation_N = 1000
num_folds = 10

def ylim_from_medians(df: pd.DataFrame, value_col: str, group_col: str, factor: float = 1.0):
    meds = df.groupby(group_col)[value_col].median()
    iqr = float(df[value_col].quantile(0.75) - df[value_col].quantile(0.25))
    pad = factor * iqr if iqr > 0 else max(1e-3, 0.1 * (abs(meds.max()) + abs(meds.min())))
    lower = float(meds.min() - pad)
    upper = float(meds.max() + pad)
    return lower, upper




# MAIN LOOP
for structure_size in structure_sizes:
    for density_level in density_levels:
        for train_N in train_N_list:
            print(f"\n{'='*80}")
            print(f"Running structure learning experiments for {structure_size} nodes, {density_level} density, train_N={train_N}...")
            print(f"{'='*80}")
            
            sampling_gtn, gtn = densities_map[structure_size][density_level]
            nodes = structures[structure_size]['nodes']
            ground_truth_network = ground_truth_networks[structure_size]
            G_0 = G_0_dict[structure_size]
            G_1 = G_1_dict[structure_size]
            cpd_types_dpm = structures[structure_size]['cpd_types_dpm']
            G_0_dpm = BayesianNetwork(nodes, [], {node: 'linear_gaussian' for node in nodes})
            G_1_dpm = BayesianNetwork(nodes, [], {node: 'dpm' for node in nodes})
            
            # Initialize lists
            shd_per_fold = {
                'NR_G0': [], 'NR_G1': [], 'UCV_G0': [], 'UCV_G1': [], 'DPM_G0': [], 'DPM_G1': [], 'NR_UCV_G0': [], 'NR_UCV_G1': []
            }
            logl_per_fold = {
                'NR_G0': [], 'NR_G1': [], 'UCV_G0': [], 'UCV_G1': [], 'DPM_G0': [], 'DPM_G1': [], 'NR_UCV_G0': [], 'NR_UCV_G1': []
            }
            true_logl_per_fold = []
            train_time_per_fold = {
                'NR_G0': [], 'NR_G1': [], 'UCV_G0': [], 'UCV_G1': [], 'DPM_G0': [], 'DPM_G1': [], 'NR_UCV_G0': [], 'NR_UCV_G1': []
            }
            
            operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
            x = pb.GreedyHillClimbing()
            
            for k in range(num_folds):
                print(f"\n--- FOLD {k+1}/{num_folds} ---")
                
                # Datasets
                train_sample = sampling_gtn(seed=k, N=train_N)
                val_sample = sampling_gtn(seed=1000 + k, N=validation_N)
                
                # True log-density
                true_logdens_vec = val_sample.apply(gtn, axis=1).values
                true_slogl = float(np.sum(true_logdens_vec))
                true_logl_per_fold.append(true_slogl)
                print(f"  True SLogL: {true_slogl:.4f}")
                
                # Structure learning for NR G0
                start_time = time.time()
                SPBNetwork_nr_G0 = pb.SemiparametricBN(nodes)
                SPBNetwork_nr_G0 = x.estimate(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_0,
                    epsilon=0.01
                )
                SPBNetwork_nr_G0.fit(train_sample)
                nr_G0_train_time = time.time() - start_time
                nr_G0_slog = float(SPBNetwork_nr_G0.slogl(val_sample))
                nr_G0_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_nr_G0.nodes(), SPBNetwork_nr_G0.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for NR G1
                start_time = time.time()
                SPBNetwork_nr_G1 = pb.SemiparametricBN(nodes)
                SPBNetwork_nr_G1 = x.estimate(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_1,
                    epsilon=0.01
                )
                SPBNetwork_nr_G1.fit(train_sample)
                nr_G1_train_time = time.time() - start_time
                nr_G1_slog = float(SPBNetwork_nr_G1.slogl(val_sample))
                nr_G1_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_nr_G1.nodes(), SPBNetwork_nr_G1.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for UCV G0
                start_time = time.time()
                SPBNetwork_ucv_G0 = pb.SemiparametricBN(nodes)
                SPBNetwork_ucv_G0 = x.estimate_wbm(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_0,
                    m_bselector=pb.UCV(),
                    epsilon=0.01
                )
                SPBNetwork_ucv_G0.fit_wbm(train_sample, pb.UCV())
                ucv_G0_train_time = time.time() - start_time
                ucv_G0_slog = float(SPBNetwork_ucv_G0.slogl(val_sample))
                ucv_G0_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_ucv_G0.nodes(), SPBNetwork_ucv_G0.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for UCV G1
                start_time = time.time()
                SPBNetwork_ucv_G1 = pb.SemiparametricBN(nodes)
                SPBNetwork_ucv_G1 = x.estimate_wbm(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_1,
                    m_bselector=pb.UCV(),
                    epsilon=0.01
                )
                SPBNetwork_ucv_G1.fit_wbm(train_sample, pb.UCV())
                ucv_G1_train_time = time.time() - start_time
                ucv_G1_slog = float(SPBNetwork_ucv_G1.slogl(val_sample))
                ucv_G1_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_ucv_G1.nodes(), SPBNetwork_ucv_G1.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for DPM G0
                start_time = time.time()
                SPBNetwork_dpm_G0 = hill_climbing_validation(G_0_dpm, train_sample, k=5, epsilon=0.01, patience=0, max_iter=100, test_size=0.2, random_state=10)
                dpm_G0_train_time = time.time() - start_time
                dpm_G0_slog = float(SPBNetwork_dpm_G0.log_likelihood_dataset(val_sample))
                dpm_G0_shd = structural_hamming_distance(
                    pb.Dag(nodes, SPBNetwork_dpm_G0.get_edges()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for DPM G1
                start_time = time.time()
                SPBNetwork_dpm_G1 = hill_climbing_validation(G_1_dpm, train_sample, k=5, epsilon=0.01, patience=0, max_iter=100, test_size=0.2, random_state=10)
                dpm_G1_train_time = time.time() - start_time
                dpm_G1_slog = float(SPBNetwork_dpm_G1.log_likelihood_dataset(val_sample))
                dpm_G1_shd = structural_hamming_distance(
                    pb.Dag(nodes, SPBNetwork_dpm_G1.get_edges()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for NR_UCV G0
                start_time = time.time()
                SPBNetwork_nr_ucv_G0 = pb.SemiparametricBN(nodes)
                SPBNetwork_nr_ucv_G0 = x.estimate(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_0,
                    epsilon=0.01
                )
                SPBNetwork_nr_ucv_G0.fit_wbm(train_sample, pb.UCV())
                nr_ucv_G0_train_time = time.time() - start_time
                nr_ucv_G0_slog = float(SPBNetwork_nr_ucv_G0.slogl(val_sample))
                nr_ucv_G0_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_nr_ucv_G0.nodes(), SPBNetwork_nr_ucv_G0.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                                
                # Structure learning for NR_UCV G1
                start_time = time.time()
                SPBNetwork_nr_ucv_G1 = pb.SemiparametricBN(nodes)
                SPBNetwork_nr_ucv_G1 = x.estimate(
                    operators=operators,
                    score=pb.ValidatedLikelihood(train_sample, seed=10, k=5),
                    start=G_1,
                    epsilon=0.01
                )
                SPBNetwork_nr_ucv_G1.fit_wbm(train_sample, pb.UCV())
                nr_ucv_G1_train_time = time.time() - start_time
                nr_ucv_G1_slog = float(SPBNetwork_nr_ucv_G1.slogl(val_sample))
                nr_ucv_G1_shd = structural_hamming_distance(
                    pb.Dag(SPBNetwork_nr_ucv_G1.nodes(), SPBNetwork_nr_ucv_G1.arcs()).to_pdag(),
                    pb.Dag(ground_truth_network.nodes(), ground_truth_network.arcs()).to_pdag()
                )
                
                # Store results
                shd_per_fold['NR_G0'].append(nr_G0_shd)
                shd_per_fold['NR_G1'].append(nr_G1_shd)
                shd_per_fold['UCV_G0'].append(ucv_G0_shd)
                shd_per_fold['UCV_G1'].append(ucv_G1_shd)
                shd_per_fold['DPM_G0'].append(dpm_G0_shd)
                shd_per_fold['DPM_G1'].append(dpm_G1_shd)
                shd_per_fold['NR_UCV_G0'].append(nr_ucv_G0_shd)
                shd_per_fold['NR_UCV_G1'].append(nr_ucv_G1_shd)
                logl_per_fold['NR_G0'].append(nr_G0_slog)
                logl_per_fold['NR_G1'].append(nr_G1_slog)
                logl_per_fold['UCV_G0'].append(ucv_G0_slog)
                logl_per_fold['UCV_G1'].append(ucv_G1_slog)
                logl_per_fold['DPM_G0'].append(dpm_G0_slog)
                logl_per_fold['DPM_G1'].append(dpm_G1_slog)
                logl_per_fold['NR_UCV_G0'].append(nr_ucv_G0_slog)
                logl_per_fold['NR_UCV_G1'].append(nr_ucv_G1_slog)
                train_time_per_fold['NR_G0'].append(nr_G0_train_time)
                train_time_per_fold['NR_G1'].append(nr_G1_train_time)
                train_time_per_fold['UCV_G0'].append(ucv_G0_train_time)
                train_time_per_fold['UCV_G1'].append(ucv_G1_train_time)
                train_time_per_fold['DPM_G0'].append(dpm_G0_train_time)
                train_time_per_fold['DPM_G1'].append(dpm_G1_train_time)
                train_time_per_fold['NR_UCV_G0'].append(nr_ucv_G0_train_time)
                train_time_per_fold['NR_UCV_G1'].append(nr_ucv_G1_train_time)
                
                # FOLD SUMMARY TABLE
                print(f"  ┌─────────────────────────────────────────────────────────────┐")
                print(f"  │ FOLD {k+1} RESULTS SUMMARY                                  │")
                print(f"  ├─────────────────────┬──────────┬──────────┬──────────┬──────┤")
                print(f"  │ Method     │   SHD  │ Abs SLogL Err │ Train T  │ SLogL  │")
                print(f"  ├─────────────────────┼──────────┼──────────┼──────────┼──────┤")
                print(f"  │ NR_G0      │{nr_G0_shd:8.0f}│{abs(nr_G0_slog - true_slogl):8.4f}│{nr_G0_train_time:8.2f}│{nr_G0_slog:7.1f}│")
                print(f"  │ NR_G1      │{nr_G1_shd:8.0f}│{abs(nr_G1_slog - true_slogl):8.4f}│{nr_G1_train_time:8.2f}│{nr_G1_slog:7.1f}│")
                print(f"  │ UCV_G0     │{ucv_G0_shd:8.0f}│{abs(ucv_G0_slog - true_slogl):8.4f}│{ucv_G0_train_time:8.2f}│{ucv_G0_slog:7.1f}│")
                print(f"  │ UCV_G1     │{ucv_G1_shd:8.0f}│{abs(ucv_G1_slog - true_slogl):8.4f}│{ucv_G1_train_time:8.2f}│{ucv_G1_slog:7.1f}│")
                print(f"  │ DPM_G0     │{dpm_G0_shd:8.0f}│{abs(dpm_G0_slog - true_slogl):8.4f}│{dpm_G0_train_time:8.2f}│{dpm_G0_slog:7.1f}│")
                print(f"  │ DPM_G1     │{dpm_G1_shd:8.0f}│{abs(dpm_G1_slog - true_slogl):8.4f}│{dpm_G1_train_time:8.2f}│{dpm_G1_slog:7.1f}│")
                print(f"  │ NR_UCV_G0  │{nr_ucv_G0_shd:8.0f}│{abs(nr_ucv_G0_slog - true_slogl):8.4f}│{nr_ucv_G0_train_time:8.2f}│{nr_ucv_G0_slog:7.1f}│")
                print(f"  │ NR_UCV_G1  │{nr_ucv_G1_shd:8.0f}│{abs(nr_ucv_G1_slog - true_slogl):8.4f}│{nr_ucv_G1_train_time:8.2f}│{nr_ucv_G1_slog:7.1f}│")
                print(f"  └─────────────────────┴──────────┴──────────┴──────────┴──────┘")
                progress = (k + 1) / num_folds * 100
                print(f"  Progress: {progress:.1f}% ({k+1}/{num_folds} folds)")
            
            print(f"\n--- ALL {num_folds} FOLDS COMPLETED FOR {structure_size}N-{density_level}-{train_N} ---")
            
            # CONVERT TO NUMPY
            for key in shd_per_fold:
                shd_per_fold[key] = np.array(shd_per_fold[key])
                logl_per_fold[key] = np.array(logl_per_fold[key])
                train_time_per_fold[key] = np.array(train_time_per_fold[key])
            
            # SAVE FILES
            shd_summary = pd.DataFrame({
                "fold": np.arange(1, num_folds + 1),
                "NR_G0_shd": shd_per_fold['NR_G0'], "NR_G1_shd": shd_per_fold['NR_G1'],
                "UCV_G0_shd": shd_per_fold['UCV_G0'], "UCV_G1_shd": shd_per_fold['UCV_G1'],
                "DPM_G0_shd": shd_per_fold['DPM_G0'], "DPM_G1_shd": shd_per_fold['DPM_G1'],
                "NR_UCV_G0_shd": shd_per_fold['NR_UCV_G0'], "NR_UCV_G1_shd": shd_per_fold['NR_UCV_G1'],
            })
            shd_csv = f"resultados_structure_learning/shd_summary_{structure_size}nodes_{density_level}_{train_N}.csv"
            shd_summary.to_csv(shd_csv, index=False)
            print(f"✓ Saved SHD summary -> {shd_csv}")
            
            logl_summary = pd.DataFrame({
                "fold": np.arange(1, num_folds + 1),
                "true_slogl": true_logl_per_fold,
                "NR_G0_slogl": logl_per_fold['NR_G0'], "NR_G0_slogl_err": logl_per_fold['NR_G0'] - np.array(true_logl_per_fold), "NR_G0_train_time": train_time_per_fold['NR_G0'],
                "NR_G1_slogl": logl_per_fold['NR_G1'], "NR_G1_slogl_err": logl_per_fold['NR_G1'] - np.array(true_logl_per_fold), "NR_G1_train_time": train_time_per_fold['NR_G1'],
                "UCV_G0_slogl": logl_per_fold['UCV_G0'], "UCV_G0_slogl_err": logl_per_fold['UCV_G0'] - np.array(true_logl_per_fold), "UCV_G0_train_time": train_time_per_fold['UCV_G0'],
                "UCV_G1_slogl": logl_per_fold['UCV_G1'], "UCV_G1_slogl_err": logl_per_fold['UCV_G1'] - np.array(true_logl_per_fold), "UCV_G1_train_time": train_time_per_fold['UCV_G1'],
                "DPM_G0_slogl": logl_per_fold['DPM_G0'], "DPM_G0_slogl_err": logl_per_fold['DPM_G0'] - np.array(true_logl_per_fold), "DPM_G0_train_time": train_time_per_fold['DPM_G0'],
                "DPM_G1_slogl": logl_per_fold['DPM_G1'], "DPM_G1_slogl_err": logl_per_fold['DPM_G1'] - np.array(true_logl_per_fold), "DPM_G1_train_time": train_time_per_fold['DPM_G1'],
                "NR_UCV_G0_slogl": logl_per_fold['NR_UCV_G0'], "NR_UCV_G0_slogl_err": logl_per_fold['NR_UCV_G0'] - np.array(true_logl_per_fold), "NR_UCV_G0_train_time": train_time_per_fold['NR_UCV_G0'],
                "NR_UCV_G1_slogl": logl_per_fold['NR_UCV_G1'], "NR_UCV_G1_slogl_err": logl_per_fold['NR_UCV_G1'] - np.array(true_logl_per_fold), "NR_UCV_G1_train_time": train_time_per_fold['NR_UCV_G1'],
            })
            logl_csv = f"resultados_structure_learning/loglikelihood_summary_{structure_size}nodes_{density_level}_{train_N}.csv"
            logl_summary.to_csv(logl_csv, index=False)
            print(f"✓ Saved SLogL summary -> {logl_csv}")
            
            # OVERALL SUMMARY
            print(f"\n{'='*80}")
            print(f"OVERALL SUMMARY - {structure_size} nodes, {density_level} density, train_N={train_N}")
            print(f"{'='*80}")
            summary_table = pd.DataFrame({
                'Method': ['NR_G0', 'NR_G1', 'UCV_G0', 'UCV_G1', 'DPM_G0', 'DPM_G1', 'NR_UCV_G0', 'NR_UCV_G1'],
                'Mean SHD': [shd_per_fold['NR_G0'].mean(), shd_per_fold['NR_G1'].mean(), shd_per_fold['UCV_G0'].mean(), shd_per_fold['UCV_G1'].mean(), shd_per_fold['DPM_G0'].mean(), shd_per_fold['DPM_G1'].mean(), shd_per_fold['NR_UCV_G0'].mean(), shd_per_fold['NR_UCV_G1'].mean()],
                'Std SHD': [shd_per_fold['NR_G0'].std(), shd_per_fold['NR_G1'].std(), shd_per_fold['UCV_G0'].std(), shd_per_fold['UCV_G1'].std(), shd_per_fold['DPM_G0'].std(), shd_per_fold['DPM_G1'].std(), shd_per_fold['NR_UCV_G0'].std(), shd_per_fold['NR_UCV_G1'].std()],
                'Mean Abs SLogL Err': [np.abs(logl_per_fold['NR_G0'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['NR_G1'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['UCV_G0'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['UCV_G1'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['DPM_G0'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['DPM_G1'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['NR_UCV_G0'] - np.array(true_logl_per_fold)).mean(), np.abs(logl_per_fold['NR_UCV_G1'] - np.array(true_logl_per_fold)).mean()],
                'Mean Train Time': [train_time_per_fold['NR_G0'].mean(), train_time_per_fold['NR_G1'].mean(), train_time_per_fold['UCV_G0'].mean(), train_time_per_fold['UCV_G1'].mean(), train_time_per_fold['DPM_G0'].mean(), train_time_per_fold['DPM_G1'].mean(), train_time_per_fold['NR_UCV_G0'].mean(), train_time_per_fold['NR_UCV_G1'].mean()]
            }).round(4)
            print(summary_table.to_string(index=False))
            print(f"{'='*80}")
            
            # SAFE PLOTTING
            try:
                # SHD Plot
                long_shd = shd_summary.melt(id_vars="fold", var_name="method", value_name="shd")
                long_shd["method"] = long_shd["method"].map({"NR_G0_shd": "NR_G0", "NR_G1_shd": "NR_G1", "UCV_G0_shd": "UCV_G0", "UCV_G1_shd": "UCV_G1", "DPM_G0_shd": "DPM_G0", "DPM_G1_shd": "DPM_G1", "NR_UCV_G0_shd": "NR_UCV_G0", "NR_UCV_G1_shd": "NR_UCV_G1"})
                shd_ymin, shd_ymax = ylim_from_medians(long_shd, "shd", "method")
                
                plt.figure(figsize=(7, 4))
                if _HAS_SNS:
                    sns.boxplot(data=long_shd, x="method", y="shd")
                    sns.stripplot(data=long_shd, x="method", y="shd", color="black", alpha=0.6, jitter=0.15)
                else:
                    methods = ["NR_G0", "NR_G1", "UCV_G0", "UCV_G1", "DPM_G0", "DPM_G1", "NR_UCV_G0", "NR_UCV_G1"]
                    data = [long_shd[long_shd["method"] == m]["shd"].values for m in methods]
                    plt.boxplot(data, labels=methods)
                plt.ylim(shd_ymin, shd_ymax)
                plt.title(f"SHD - {structure_size}N {density_level} {train_N}")
                plt.tight_layout()
                shd_png = f"resultados_structure_learning/shd_summary_{structure_size}nodes_{density_level}_{train_N}.png"
                plt.savefig(shd_png, dpi=200, bbox_inches='tight')
                plt.close()  # CRITICAL: Close figure immediately!
                print(f"✓ Saved SHD plot -> {shd_png}")
                
                # SLogL Error Plot
                long_slogl_err = logl_summary.melt(
                    id_vars="fold", value_vars=["NR_G0_slogl_err", "NR_G1_slogl_err", "UCV_G0_slogl_err", "UCV_G1_slogl_err", "DPM_G0_slogl_err", "DPM_G1_slogl_err", "NR_UCV_G0_slogl_err", "NR_UCV_G1_slogl_err"],
                    var_name="method", value_name="slogl_err"
                )
                long_slogl_err["method"] = long_slogl_err["method"].map({
                    "NR_G0_slogl_err": "NR_G0", "NR_G1_slogl_err": "NR_G1", "UCV_G0_slogl_err": "UCV_G0", "UCV_G1_slogl_err": "UCV_G1", "DPM_G0_slogl_err": "DPM_G0", "DPM_G1_slogl_err": "DPM_G1", "NR_UCV_G0_slogl_err": "NR_UCV_G0", "NR_UCV_G1_slogl_err": "NR_UCV_G1"
                })
                long_slogl_err["slogl_err"] = long_slogl_err["slogl_err"].abs()
                slogl_ymin, slogl_ymax = ylim_from_medians(long_slogl_err, "slogl_err", "method")
                
                plt.figure(figsize=(7, 4))
                if _HAS_SNS:
                    sns.boxplot(data=long_slogl_err, x="method", y="slogl_err")
                    sns.stripplot(data=long_slogl_err, x="method", y="slogl_err", color="black", alpha=0.6, jitter=0.15)
                else:
                    methods = ["NR_G0", "NR_G1", "UCV_G0", "UCV_G1", "DPM_G0", "DPM_G1", "NR_UCV_G0", "NR_UCV_G1"]
                    data = [long_slogl_err[long_slogl_err["method"] == m]["slogl_err"].values for m in methods]
                    plt.boxplot(data, labels=methods)
                plt.ylim(slogl_ymin, slogl_ymax)
                plt.title(f"Abs SLogL Error - {structure_size}N {density_level} {train_N}")
                plt.tight_layout()
                slogl_png = f"resultados_structure_learning/loglikelihood_summary_{structure_size}nodes_{density_level}_{train_N}.png"
                plt.savefig(slogl_png, dpi=200, bbox_inches='tight')
                plt.close()  # CRITICAL: Close figure immediately!
                print(f"✓ Saved SLogL plot -> {slogl_png}")
                
            except Exception as plot_error:
                print(f"⚠️ Plotting error (non-critical): {plot_error}")
                print("✓ Files saved successfully anyway!")
            
            print(f"{'='*80}\n")

print("\n🎉 ALL STRUCTURE LEARNING EXPERIMENTS COMPLETED SUCCESSFULLY!")