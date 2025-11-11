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
from dpm_spbn import BayesianNetwork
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


try:
    import seaborn as sns
    _HAS_SNS = True
except ImportError:
    _HAS_SNS = False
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

# Configurable parameters (you can change these)
structure_sizes = [5 ]  # Select structures to run
density_levels = [ 'smooth']  # Select densities to run 'smooth', 'medium', 'rough'
train_N = 200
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
        print(f"\n{'='*80}")
        print(f"Running experiments for {structure_size} nodes, {density_level} density...")
        print(f"{'='*80}")
        
        sampling_gtn, gtn = densities_map[structure_size][density_level]
        nodes = structures[structure_size]['nodes']
        arcs = structures[structure_size]['arcs']
        node_types_pb = [(node, structures[structure_size]['node_types_pb'][node]) for node in nodes]
        cpd_types_dpm = structures[structure_size]['cpd_types_dpm']
        
        ground_truth_network = pb.SemiparametricBN(nodes, arcs=arcs, node_types=node_types_pb)
        dpm_net = BayesianNetwork(nodes, arcs, cpd_types_dpm)
        
        # Initialize lists
        errors_df = pd.DataFrame({'row_in_fold': np.arange(validation_N, dtype=int)})
        SPNR_mae_per_fold, SPUCV_mae_per_fold, SPDPM_mae_per_fold = [], [], []
        nr_val_slogl, ucv_val_slogl, dpm_val_slogl = [], [], []
        true_val_slogl = []
        nr_slogl_abs_err, ucv_slogl_abs_err, dpm_slogl_abs_err = [], [], []
        nr_train_time, ucv_train_time, dpm_train_time = [], [], []
        
        for k in range(num_folds):
            print(f"\n--- FOLD {k+1}/{num_folds} ---")
            
            # Datasets
            train_sample = sampling_gtn(seed=k, N=train_N)
            val_sample = sampling_gtn(seed=1000 + k, N=validation_N)
            
            # True log-density
            true_logdens_vec = val_sample.apply(gtn, axis=1).values
            true_dens = np.exp(true_logdens_vec)
            true_slogl = float(np.sum(true_logdens_vec))
            print(f"  True SLogL: {true_slogl:.4f}")
            
            # SPBN NR
            SPBNetwork_nr = ground_truth_network.clone()
            start_time = time.time()
            SPBNetwork_nr.fit(train_sample)
            nr_train_time_fold = time.time() - start_time
            
            spnr_pred = np.empty(validation_N, dtype=float)
            for i, row in enumerate(val_sample.itertuples(index=False, name=None)):
                instance_df = pd.DataFrame([row], columns=val_sample.columns)
                spnr_pred[i] = np.exp(SPBNetwork_nr.logl(instance_df)[0])
            spnr_mae = np.abs(spnr_pred - true_dens).mean()
            nr_s = float(SPBNetwork_nr.slogl(val_sample))
            nr_slogl_abs_err_fold = abs(nr_s - true_slogl)
            
            # SPBN UCV
            SPBNetwork_ucv = ground_truth_network.clone()
            start_time = time.time()
            SPBNetwork_ucv.fit_wbm(train_sample, pb.UCV())
            ucv_train_time_fold = time.time() - start_time
            
            spucv_pred = np.empty(validation_N, dtype=float)
            for i, row in enumerate(val_sample.itertuples(index=False, name=None)):
                instance_df = pd.DataFrame([row], columns=val_sample.columns)
                spucv_pred[i] = np.exp(SPBNetwork_ucv.logl(instance_df)[0])
            spucv_mae = np.abs(spucv_pred - true_dens).mean()
            ucv_s = float(SPBNetwork_ucv.slogl(val_sample))
            ucv_slogl_abs_err_fold = abs(ucv_s - true_slogl)
            
            # SPBN DPM
            start_time = time.time()
            dpm_net.learn_cpds(train_sample)
            dpm_train_time_fold = time.time() - start_time
            
            spdpm_pred = np.empty(validation_N, dtype=float)
            for i, row in enumerate(val_sample.itertuples(index=False, name=None)):
                instance_df = pd.DataFrame([row], columns=val_sample.columns)
                spdpm_pred[i] = np.exp(dpm_net.log_likelihood_dataset(instance_df))
            spdpm_mae = np.abs(spdpm_pred - true_dens).mean()
            dpm_s = float(dpm_net.log_likelihood_dataset(val_sample))
            dpm_slogl_abs_err_fold = abs(dpm_s - true_slogl)
            
            # Store results
            errors_df[f"SPNR_abs_error_fold{k+1}"] = np.abs(spnr_pred - true_dens)
            errors_df[f"SPUCV_abs_error_fold{k+1}"] = np.abs(spucv_pred - true_dens)
            errors_df[f"SPDPM_abs_error_fold{k+1}"] = np.abs(spdpm_pred - true_dens)
            
            SPNR_mae_per_fold.append(spnr_mae)
            SPUCV_mae_per_fold.append(spucv_mae)
            SPDPM_mae_per_fold.append(spdpm_mae)
            nr_val_slogl.append(nr_s)
            ucv_val_slogl.append(ucv_s)
            dpm_val_slogl.append(dpm_s)
            true_val_slogl.append(true_slogl)
            nr_slogl_abs_err.append(nr_slogl_abs_err_fold)
            ucv_slogl_abs_err.append(ucv_slogl_abs_err_fold)
            dpm_slogl_abs_err.append(dpm_slogl_abs_err_fold)
            nr_train_time.append(nr_train_time_fold)
            ucv_train_time.append(ucv_train_time_fold)
            dpm_train_time.append(dpm_train_time_fold)
            
            # FOLD SUMMARY TABLE
            print(f"  ┌─────────────────────────────────────────────────────────────┐")
            print(f"  │ FOLD {k+1} RESULTS SUMMARY                                  │")
            print(f"  ├─────────────────────┬──────────┬──────────┬──────────┬──────┤")
            print(f"  │ Method     │   MAE  │ SLogL Err │ Train T  │ SLogL  │")
            print(f"  ├─────────────────────┼──────────┼──────────┼──────────┼──────┤")
            print(f"  │ NR         │{spnr_mae:8.4f}│{nr_slogl_abs_err_fold:8.4f}│{nr_train_time_fold:8.2f}│{nr_s:7.1f}│")
            print(f"  │ UCV        │{spucv_mae:8.4f}│{ucv_slogl_abs_err_fold:8.4f}│{ucv_train_time_fold:8.2f}│{ucv_s:7.1f}│")
            print(f"  │ DPM        │{spdpm_mae:8.4f}│{dpm_slogl_abs_err_fold:8.4f}│{dpm_train_time_fold:8.2f}│{dpm_s:7.1f}│")
            print(f"  └─────────────────────┴──────────┴──────────┴──────────┴──────┘")
            progress = (k + 1) / num_folds * 100
            print(f"  Progress: {progress:.1f}% ({k+1}/{num_folds} folds)")
        
        print(f"\n--- ALL {num_folds} FOLDS COMPLETED FOR {structure_size}N-{density_level} ---")
        
        # CONVERT TO NUMPY
        SPNR_mae_per_fold = np.array(SPNR_mae_per_fold)
        SPUCV_mae_per_fold = np.array(SPUCV_mae_per_fold)
        SPDPM_mae_per_fold = np.array(SPDPM_mae_per_fold)
        nr_slogl_abs_err = np.array(nr_slogl_abs_err)
        ucv_slogl_abs_err = np.array(ucv_slogl_abs_err)
        dpm_slogl_abs_err = np.array(dpm_slogl_abs_err)
        nr_train_time = np.array(nr_train_time)
        ucv_train_time = np.array(ucv_train_time)
        dpm_train_time = np.array(dpm_train_time)
        
        # SAVE FILES
        errors_csv = f"resultados_fixed_structure/per_row_abs_errors_{structure_size}nodes_{density_level}_{train_N}.csv"
        errors_df.to_csv(errors_csv, index=False)
        print(f"✓ Saved per-row errors -> {errors_csv}")
        
        mae_summary = pd.DataFrame({
            "fold": np.arange(1, num_folds + 1),
            "SPNR_mae": SPNR_mae_per_fold, "SPUCV_mae": SPUCV_mae_per_fold, "SPDPM_mae": SPDPM_mae_per_fold,
        })
        mae_csv = f"resultados_fixed_structure/mae_error_{structure_size}nodes_{density_level}_{train_N}.csv"
        mae_summary.to_csv(mae_csv, index=False)
        print(f"✓ Saved MAE summary -> {mae_csv}")
        
        slogl_per_fold = pd.DataFrame({
            "fold": np.arange(1, num_folds + 1),
            "true_slogl": true_val_slogl,
            "NR_slogl": nr_val_slogl, "NR_slogl_abs_err": nr_slogl_abs_err, "NR_train_time": nr_train_time,
            "UCV_slogl": ucv_val_slogl, "UCV_slogl_abs_err": ucv_slogl_abs_err, "UCV_train_time": ucv_train_time,
            "DPM_slogl": dpm_val_slogl, "DPM_slogl_abs_err": dpm_slogl_abs_err, "DPM_train_time": dpm_train_time,
        })
        slogl_csv = f"resultados_fixed_structure/loglikelihood_error_{structure_size}nodes_{density_level}_{train_N}.csv"
        slogl_per_fold.to_csv(slogl_csv, index=False)
        print(f"✓ Saved SLogL summary -> {slogl_csv}")
        
        # OVERALL SUMMARY
        print(f"\n{'='*80}")
        print(f"OVERALL SUMMARY - {structure_size} nodes, {density_level} density")
        print(f"{'='*80}")
        summary_table = pd.DataFrame({
            'Method': ['NR', 'UCV', 'DPM'],
            'Mean MAE': [SPNR_mae_per_fold.mean(), SPUCV_mae_per_fold.mean(), SPDPM_mae_per_fold.mean()],
            'Std MAE': [SPNR_mae_per_fold.std(), SPUCV_mae_per_fold.std(), SPDPM_mae_per_fold.std()],
            'Mean SLogL Err': [nr_slogl_abs_err.mean(), ucv_slogl_abs_err.mean(), dpm_slogl_abs_err.mean()],
            'Mean Train Time': [nr_train_time.mean(), ucv_train_time.mean(), dpm_train_time.mean()]
        }).round(4)
        print(summary_table.to_string(index=False))
        print(f"{'='*80}")
        
        # SAFE PLOTTING
        try:
            # MAE Plot
            long_mae = mae_summary.melt(id_vars="fold", var_name="method", value_name="mae")
            long_mae["method"] = long_mae["method"].map({"SPNR_mae": "NR", "SPUCV_mae": "UCV", "SPDPM_mae": "DPM"})
            mae_ymin, mae_ymax = ylim_from_medians(long_mae, "mae", "method")
            
            plt.figure(figsize=(7, 4))
            if _HAS_SNS:
                sns.boxplot(data=long_mae, x="method", y="mae")
                sns.stripplot(data=long_mae, x="method", y="mae", color="black", alpha=0.6, jitter=0.15)
            else:
                methods = ["NR", "UCV", "DPM"]
                data = [long_mae[long_mae["method"] == m]["mae"].values for m in methods]
                plt.boxplot(data, labels=methods)
            plt.ylim(mae_ymin, mae_ymax)
            plt.title(f"MAE - {structure_size}N {density_level}")
            plt.tight_layout()
            mae_png = f"resultados_fixed_structure/mae_error_{structure_size}nodes_{density_level}_{train_N}.png"
            plt.savefig(mae_png, dpi=200, bbox_inches='tight')
            plt.close()  # CRITICAL: Close figure immediately!
            print(f"✓ Saved MAE plot -> {mae_png}")
            
            # SLogL Plot
            long_slogl_abs = slogl_per_fold.melt(
                id_vars="fold", value_vars=["NR_slogl_abs_err", "UCV_slogl_abs_err", "DPM_slogl_abs_err"],
                var_name="method", value_name="slogl_abs_err"
            )
            long_slogl_abs["method"] = long_slogl_abs["method"].map({
                "NR_slogl_abs_err": "NR", "UCV_slogl_abs_err": "UCV", "DPM_slogl_abs_err": "DPM"
            })
            slogl_ymin, slogl_ymax = ylim_from_medians(long_slogl_abs, "slogl_abs_err", "method")
            
            plt.figure(figsize=(7, 4))
            if _HAS_SNS:
                sns.boxplot(data=long_slogl_abs, x="method", y="slogl_abs_err")
                sns.stripplot(data=long_slogl_abs, x="method", y="slogl_abs_err", color="black", alpha=0.6, jitter=0.15)
            else:
                methods = ["NR", "UCV", "DPM"]
                data = [long_slogl_abs[long_slogl_abs["method"] == m]["slogl_abs_err"].values for m in methods]
                plt.boxplot(data, labels=methods)
            plt.ylim(slogl_ymin, slogl_ymax)
            plt.title(f"SLogL Error - {structure_size}N {density_level}")
            plt.tight_layout()
            slogl_png = f"resultados_fixed_structure/loglikelihood_error_{structure_size}nodes_{density_level}_{train_N}.png"
            plt.savefig(slogl_png, dpi=200, bbox_inches='tight')
            plt.close()  # CRITICAL: Close figure immediately!
            print(f"✓ Saved SLogL plot -> {slogl_png}")
            
        except Exception as plot_error:
            print(f"⚠️ Plotting error (non-critical): {plot_error}")
            print("✓ Files saved successfully anyway!")
        
        print(f"{'='*80}\n")

print("\n🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")