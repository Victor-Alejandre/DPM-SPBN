import os
import time
import numpy as np
import pandas as pd
import networkx as nx

# Import all your models from the local gpcbn.py file
from gpcbn import GPCBN, SemiparametricBN, NadarayaWatson, GaussianCBN

# Import your density functions
try:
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
except ImportError:
    print("Error: 'densities.py' not found. Please ensure your sampling module is in the directory.")
    exit()

# ==========================================
# EXPERIMENT SETUP
# ==========================================

# Define Structures (Nodes and Arcs only)
structures = {
    5: {
        'nodes': ['A', 'B', 'C', 'D', 'E'],
        'arcs': [('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')]
    },
    10: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
        'arcs': [('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')]
    },
    15: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
        'arcs': [('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'),
                 ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'),
                 ('M', 'L'), ('N', 'M'), ('O', 'M')]
    }
}

# Define densities mapping
all_densities_map = {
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

# Configurable parameters

structure_sizes = [10, 15]  # Select structures to run
density_levels = ['smooth', 'medium', 'rough']  # Include all density levels
training_sizes = [100000]  # Different sizes for training datasets
validation_sizes = [10000]  # Different sizes for validation datasets
iterations = 10  # Number of iterations per configuration

# Ensure results directory exists
os.makedirs('resultados_fixed_structure', exist_ok=True)

# MAIN LOOP
results = []
for structure_size in structure_sizes:
    print(f"\n{'='*80}")
    print(f"Running prediction time experiments for {structure_size} nodes... ({iterations} iterations per config)")
    print(f"{'='*80}")

    # Build DAG once per structure size
    nodes = structures[structure_size]['nodes']
    arcs = structures[structure_size]['arcs']
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    dag.add_edges_from(arcs)

    for train_size in training_sizes:
        print(f"\n--- Training size: {train_size} ---")

        for density_level in density_levels:
            if structure_size == 10 and density_level != 'rough':
                continue
            print(f"\n--- Density level: {density_level} ---")

            sampling_func, log_density_func = all_densities_map[structure_size][density_level]

            for iteration in range(iterations):
                print(f"  Iteration {iteration + 1}/{iterations}")

                # Generate training dataset once per iteration
                training_sample = sampling_func(seed=iteration, N=train_size)

                # --- Fit GPCBN (Pair-Copula) ---
                gpcbn = GPCBN(dag)
                start_time = time.time()
                gpcbn.fit(training_sample)
                gpcbn_train_time = time.time() - start_time
                
                # --- Fit GaussianCBN (Multivariate Copula) ---
                gcbn = GaussianCBN(dag)
                start_time = time.time()
                gcbn.fit(training_sample)
                gcbn_train_time = time.time() - start_time

                # --- Fit SemiparametricBN ---
                spbn = SemiparametricBN(dag, alpha=0.05)
                start_time = time.time()
                spbn.fit(training_sample)
                spbn_train_time = time.time() - start_time

                # Loop over validation sizes
                for val_size in validation_sizes:
                    print(f"    Validation size: {val_size}")

                    # Generate validation dataset
                    validation_sample = sampling_func(seed=1000 + iteration, N=val_size)

                    # Compute true slog likelihood
                    true_logdens_vec = validation_sample.apply(log_density_func, axis=1).values
                    true_slogl = float(np.sum(true_logdens_vec))

                    # Compute slogl and times for GPCBN
                    start_time = time.time()
                    gpcbn_logdens_vec = gpcbn.log_density(validation_sample)
                    gpcbn_time = time.time() - start_time
                    gpcbn_slogl = float(np.sum(gpcbn_logdens_vec))
                    gpcbn_slogl_abs_err = abs(gpcbn_slogl - true_slogl)
                    
                    # Compute slogl and times for GaussianCBN
                    start_time = time.time()
                    gcbn_logdens_vec = gcbn.log_density(validation_sample)
                    gcbn_time = time.time() - start_time
                    gcbn_slogl = float(np.sum(gcbn_logdens_vec))
                    gcbn_slogl_abs_err = abs(gcbn_slogl - true_slogl)

                    # Compute slogl and times for SemiparametricBN
                    start_time = time.time()
                    spbn_logdens_vec = spbn.log_density(validation_sample)
                    spbn_time = time.time() - start_time
                    spbn_slogl = float(np.sum(spbn_logdens_vec))
                    spbn_slogl_abs_err = abs(spbn_slogl - true_slogl)

                    # Store results
                    results.append({
                        'iteration': iteration,
                        'structure_size': structure_size,
                        'density_level': density_level,
                        'training_size': train_size,
                        'validation_size': val_size,
                        'GPCBN_train_time': round(gpcbn_train_time, 4),
                        'GPCBN_time': round(gpcbn_time * 1e6, 2), # Scaled to microseconds
                        'GPCBN_slogl_abs_err': round(gpcbn_slogl_abs_err, 4),
                        'GCBN_train_time': round(gcbn_train_time, 4),
                        'GCBN_time': round(gcbn_time * 1e6, 2), # Scaled to microseconds
                        'GCBN_slogl_abs_err': round(gcbn_slogl_abs_err, 4),
                        'SPBN_train_time': round(spbn_train_time, 4),
                        'SPBN_time': round(spbn_time * 1e6, 2), # Scaled to microseconds
                        'SPBN_slogl_abs_err': round(spbn_slogl_abs_err, 4)
                    })

                # Save results after each iteration
                iteration_results = [
                    r for r in results 
                    if r['structure_size'] == structure_size 
                    and r['density_level'] == density_level 
                    and r['training_size'] == train_size 
                    and r['iteration'] == iteration
                ]
                iteration_df = pd.DataFrame(iteration_results)
                
                # Naming matches original code structure
                results_csv = f"resultados_fixed_structure/variants_validation_prediction_time_experiments_{structure_size}_{train_size}_2.csv"
                
                # Check if file exists to determine if we need header
                file_exists = os.path.exists(results_csv)
                iteration_df.to_csv(results_csv, mode='a', header=not file_exists, index=False)
                print(f"✓ Saved results for iteration {iteration + 1}, density {density_level}, training size {train_size} -> {results_csv}")

# Summarize results
results_df = pd.DataFrame(results)
summary = results_df.groupby(['structure_size', 'density_level', 'training_size', 'validation_size']).agg(
    GPCBN_train_time_mean=('GPCBN_train_time', 'mean'),
    GPCBN_train_time_std=('GPCBN_train_time', 'std'),
    GPCBN_time_mean=('GPCBN_time', 'mean'),
    GPCBN_time_std=('GPCBN_time', 'std'),
    GPCBN_slogl_abs_err_mean=('GPCBN_slogl_abs_err', 'mean'),
    GPCBN_slogl_abs_err_std=('GPCBN_slogl_abs_err', 'std'),
    GCBN_train_time_mean=('GCBN_train_time', 'mean'),
    GCBN_train_time_std=('GCBN_train_time', 'std'),
    GCBN_time_mean=('GCBN_time', 'mean'),
    GCBN_time_std=('GCBN_time', 'std'),
    GCBN_slogl_abs_err_mean=('GCBN_slogl_abs_err', 'mean'),
    GCBN_slogl_abs_err_std=('GCBN_slogl_abs_err', 'std'),
    SPBN_train_time_mean=('SPBN_train_time', 'mean'),
    SPBN_train_time_std=('SPBN_train_time', 'std'),
    SPBN_time_mean=('SPBN_time', 'mean'),
    SPBN_time_std=('SPBN_time', 'std'),
    SPBN_slogl_abs_err_mean=('SPBN_slogl_abs_err', 'mean'),
    SPBN_slogl_abs_err_std=('SPBN_slogl_abs_err', 'std')
).reset_index()

# Display results separately for each combination
for structure_size in structure_sizes:
    for density_level in density_levels:
        for train_size in training_sizes:
            for val_size in validation_sizes:
                subset = summary[
                    (summary['structure_size'] == structure_size) &
                    (summary['density_level'] == density_level) &
                    (summary['training_size'] == train_size) &
                    (summary['validation_size'] == val_size)
                ]
                if not subset.empty:
                    print(f"\nResults for Structure Size: {structure_size}, Density Level: {density_level}, Training Size: {train_size}, Validation Size: {val_size}")
                    print(subset.to_string(index=False))

print("\n🎉 ALL PREDICTION TIME EXPERIMENTS COMPLETED SUCCESSFULLY!")