import os
import time
import numpy as np
import pandas as pd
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
import pybnesian as pb



# Define structures for 5, 10, 15 nodes
structures = {
    5: {
        'nodes': ['A', 'B', 'C', 'D', 'E'],
        'arcs': [('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
        'node_types': {
            'A': pb.LinearGaussianCPDType(),
            'B': pb.CKDEType(),
            'C': pb.CKDEType(),
            'D': pb.LinearGaussianCPDType(),
            'E': pb.CKDEType()
        }
    },
    10: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
        'arcs': [('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')],
        'node_types': {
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
        }
    },
    15: {
        'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
        'arcs': [('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'),
                 ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'),
                 ('M', 'L'), ('N', 'M'), ('O', 'M')],
        'node_types': {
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
        }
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
structure_sizes = [5, 10, 15]  # Select structures to run
density_levels = [ 'smooth', 'medium', 'rough']  # Include all density levels
training_sizes = [10000]  # Different sizes for training datasets
validation_sizes = [10000]  # Different sizes for validation datasets
iterations = 50  # Number of iterations per configuration

# MAIN LOOP
results = []
for structure_size in structure_sizes:
    print(f"\n{'='*80}")
    print(f"Running prediction time experiments for {structure_size} nodes... ({iterations} iterations per config)")
    print(f"{'='*80}")

    nodes = structures[structure_size]['nodes']
    arcs = structures[structure_size]['arcs']
    node_types = [(node, structures[structure_size]['node_types'][node]) for node in nodes]

    for train_size in training_sizes:
        print(f"\n--- Training size: {train_size} ---")

        # Collect results for this structure_size and train_size across all densities
        structure_train_results = []
        results_csv = f"resultados_fixed_structure/validation_prediction_time_experiments_{structure_size}_{train_size}_4.csv"

        for density_level in density_levels:
            print(f"\n--- Density level: {density_level} ---")
            if structure_size == 5 and density_level != 'rough':
                continue
            sampling_func, log_density_func = all_densities_map[structure_size][density_level]

            ground_truth_network = pb.SemiparametricBN(nodes, arcs=arcs, node_types=node_types)

            for iteration in range(10, iterations):
                print(f"  Iteration {iteration + 1}/{iterations}")
                # Generate training dataset once per iteration
                training_sample = sampling_func(seed=iteration, N=train_size)

                # Fit networks once per iteration (moved outside val_size loop)
                SPBNetwork_nr = ground_truth_network.clone()
                start_time = time.time()
                SPBNetwork_nr.fit(training_sample)
                nr_train_time = time.time() - start_time

                SPBNetwork_ucv = ground_truth_network.clone()
                start_time = time.time()
                SPBNetwork_ucv.fit_wbm(training_sample, pb.UCV())
                ucv_train_time = time.time() - start_time

                dpm_node_types = [(node, pb.CDPMType()) if isinstance(cpd, pb.CKDEType) else (node, cpd) for node, cpd in node_types]
                dpm_spbn_network = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=dpm_node_types)
                start_time = time.time()
                dpm_spbn_network.fit(training_sample)
                dpm_spbn_train_time = time.time() - start_time

                dpm_factor = pb.DPM(nodes)
                start_time = time.time()
                dpm_factor.fit(training_sample)
                dpm_train_time = time.time() - start_time

                # Now loop over validation sizes to compute slogl (no refitting)
                for val_size in validation_sizes:
                    print(f"    Validation size: {val_size}")

                    # Generate validation dataset
                    validation_sample = sampling_func(seed=1000 + iteration, N=val_size)

                    # Compute true slog likelihood
                    true_logdens_vec = validation_sample.apply(log_density_func, axis=1).values
                    true_slogl = float(np.sum(true_logdens_vec))

                    # Compute slogl and times for each model
                    start_time = time.time()
                    nr_slogl = SPBNetwork_nr.slogl(validation_sample)
                    nr_time = time.time() - start_time
                    nr_slogl_abs_err = abs(nr_slogl - true_slogl)

                    start_time = time.time()
                    ucv_slogl = SPBNetwork_ucv.slogl(validation_sample)
                    ucv_time = time.time() - start_time
                    ucv_slogl_abs_err = abs(ucv_slogl - true_slogl)

                    start_time = time.time()
                    dpm_spbn_slogl = dpm_spbn_network.slogl(validation_sample)
                    dpm_spbn_time = time.time() - start_time
                    dpm_spbn_slogl_abs_err = abs(dpm_spbn_slogl - true_slogl)

                    start_time = time.time()
                    dpm_slogl = dpm_factor.slogl(validation_sample)
                    dpm_time = time.time() - start_time
                    dpm_slogl_abs_err = abs(dpm_slogl - true_slogl)

                # Store results
                result = {
                    'iteration': iteration,
                    'structure_size': structure_size,
                    'density_level': density_level,
                    'training_size': train_size,
                    'validation_size': val_size,
                    'NR_train_time': round(nr_train_time, 4),
                    'NR_time': round(nr_time * 1e6, 2),
                    'NR_slogl_abs_err': round(nr_slogl_abs_err, 4),
                    'UCV_train_time': round(ucv_train_time, 4),
                    'UCV_time': round(ucv_time * 1e6, 2),
                    'UCV_slogl_abs_err': round(ucv_slogl_abs_err, 4),
                    'DPM_SPBN_train_time': round(dpm_spbn_train_time, 4),
                    'DPM_SPBN_time': round(dpm_spbn_time * 1e6, 2),
                    'DPM_SPBN_slogl_abs_err': round(dpm_spbn_slogl_abs_err, 4),
                    'DPM_train_time': round(dpm_train_time, 4),
                    'DPM_time': round(dpm_time * 1e6, 2),
                    'DPM_slogl_abs_err': round(dpm_slogl_abs_err, 4)
                }
                results.append(result)
                structure_train_results.append(result)

                # Save partial results after each iteration
                partial_df = pd.DataFrame(structure_train_results)
                partial_df.to_csv(results_csv, index=False)
                print(f"✓ Partial results saved after iteration {iteration + 1} for density {density_level}")

        # After all density_levels for this train_size and structure_size, save the combined results
        structure_train_df = pd.DataFrame(structure_train_results)
        structure_train_df.to_csv(results_csv, index=False)
        print(f"✓ Saved combined results for structure {structure_size}, training size {train_size} -> {results_csv}")

# Summarize results
results_df = pd.DataFrame(results)
summary = results_df.groupby(['structure_size', 'density_level', 'training_size', 'validation_size']).agg(
    NR_train_time_mean=('NR_train_time', 'mean'),
    NR_train_time_std=('NR_train_time', 'std'),
    NR_time_mean=('NR_time', 'mean'),
    NR_time_std=('NR_time', 'std'),
    NR_slogl_abs_err_mean=('NR_slogl_abs_err', 'mean'),
    NR_slogl_abs_err_std=('NR_slogl_abs_err', 'std'),
    UCV_train_time_mean=('UCV_train_time', 'mean'),
    UCV_train_time_std=('UCV_train_time', 'std'),
    UCV_time_mean=('UCV_time', 'mean'),
    UCV_time_std=('UCV_time', 'std'),
    UCV_slogl_abs_err_mean=('UCV_slogl_abs_err', 'mean'),
    UCV_slogl_abs_err_std=('UCV_slogl_abs_err', 'std'),
    DPM_SPBN_train_time_mean=('DPM_SPBN_train_time', 'mean'),
    DPM_SPBN_train_time_std=('DPM_SPBN_train_time', 'std'),
    DPM_SPBN_time_mean=('DPM_SPBN_time', 'mean'),
    DPM_SPBN_time_std=('DPM_SPBN_time', 'std'),
    DPM_SPBN_slogl_abs_err_mean=('DPM_SPBN_slogl_abs_err', 'mean'),
    DPM_SPBN_slogl_abs_err_std=('DPM_SPBN_slogl_abs_err', 'std'),
    DPM_train_time_mean=('DPM_train_time', 'mean'),
    DPM_train_time_std=('DPM_train_time', 'std'),
    DPM_time_mean=('DPM_time', 'mean'),
    DPM_time_std=('DPM_time', 'std'),
    DPM_slogl_abs_err_mean=('DPM_slogl_abs_err', 'mean'),
    DPM_slogl_abs_err_std=('DPM_slogl_abs_err', 'std')
).reset_index()


# Display results separately for each combination
for structure_size in structure_sizes:
    for density_level in density_levels:
        for train_size in training_sizes:
            for val_size in validation_sizes:
                subset = results_df[
                    (results_df['structure_size'] == structure_size) &
                    (results_df['density_level'] == density_level) &
                    (results_df['training_size'] == train_size) &
                    (results_df['validation_size'] == val_size)
                ]
                print(f"\nResults for Structure Size: {structure_size}, Density Level: {density_level}, Training Size: {train_size}, Validation Size: {val_size}")
                print(subset.to_string(index=False))

print("\n🎉 ALL PREDICTION TIME EXPERIMENTS COMPLETED SUCCESSFULLY!")
