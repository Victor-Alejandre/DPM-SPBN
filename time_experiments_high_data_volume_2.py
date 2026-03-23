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

structures = {
    5: { 'nodes': ['A', 'B', 'C', 'D', 'E'], 'arcs': [('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')],
         'node_types': {'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.CKDEType(), 'D': pb.LinearGaussianCPDType(), 'E': pb.CKDEType()} },
    10: { 'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
          'arcs': [('A', 'E'), ('A', 'F'), ('A', 'D'), ('B', 'C'), ('B', 'F'), ('B', 'G'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('D', 'H'), ('E', 'F'), ('E', 'J'), ('F', 'G'), ('F', 'J'), ('G', 'J'), ('H', 'G'), ('H', 'J'), ('I', 'J')],
          'node_types': {'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.CKDEType(), 'D': pb.LinearGaussianCPDType(), 'E': pb.LinearGaussianCPDType(), 'F': pb.CKDEType(), 'G': pb.CKDEType(), 'H': pb.CKDEType(), 'I': pb.LinearGaussianCPDType(), 'J': pb.CKDEType()} },
    15: { 'nodes': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'],
          'arcs': [('A', 'B'), ('A', 'F'), ('A', 'G'), ('B', 'C'), ('C', 'G'), ('C', 'H'), ('D', 'C'), ('D', 'I'), ('E', 'I'), ('E', 'J'), ('F', 'L'), ('G', 'L'), ('H', 'G'), ('H', 'M'), ('H', 'N'), ('I', 'M'), ('I', 'N'), ('J', 'N'), ('K', 'M'), ('K', 'L'), ('M', 'L'), ('N', 'M'), ('O', 'M')],
          'node_types': {'A': pb.LinearGaussianCPDType(), 'B': pb.CKDEType(), 'C': pb.LinearGaussianCPDType(), 'D': pb.CKDEType(), 'E': pb.CKDEType(), 'F': pb.CKDEType(), 'G': pb.CKDEType(), 'H': pb.CKDEType(), 'I': pb.CKDEType(), 'J': pb.LinearGaussianCPDType(), 'K': pb.CKDEType(), 'L': pb.CKDEType(), 'M': pb.CKDEType(), 'N': pb.LinearGaussianCPDType(), 'O': pb.CKDEType()} }
}

all_densities_map = {
    5: {'smooth': (sampling_five_smooth, log_density_five_smooth), 'medium': (sampling_five_medium, log_density_five_medium), 'rough': (sampling_five_rough, log_density_five_rough)},
    10: {'smooth': (sampling_ten_smooth, log_density_ten_smooth), 'medium': (sampling_ten_medium, log_density_ten_medium), 'rough': (sampling_ten_rough, log_density_ten_rough)},
    15: {'smooth': (sampling_fifteen_smooth, log_density_fifteen_smooth), 'medium': (sampling_fifteen_medium, log_density_fifteen_medium), 'rough': (sampling_fifteen_rough, log_density_fifteen_rough)}
}

# Restored Full Grid
structure_sizes = [5, 10, 15]
density_levels = ['smooth', 'medium', 'rough']
training_sizes = [100000]
validation_sizes = [10000]
n_components_grid = [10, 20]
iterations = 50 

results = []
for structure_size in structure_sizes:
    nodes = structures[structure_size]['nodes']
    arcs = structures[structure_size]['arcs']
    node_types = [(node, structures[structure_size]['node_types'][node]) for node in nodes]
    
    dpm_node_types = [(node, pb.CDPMType()) if isinstance(cpd, pb.CKDEType) else (node, cpd) for node, cpd in node_types]
    base_spbn = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=dpm_node_types)

    for train_size in training_sizes:
        structure_train_results = []
        results_csv = f"resultados_fixed_structure/high_volume_CAVI_DPCAVI_{structure_size}_{train_size}.csv"

        for density_level in density_levels:
            sampling_func, log_density_func = all_densities_map[structure_size][density_level]

            for iteration in range(iterations):
                print(f"\n[{structure_size}N | {density_level}] Iteration {iteration + 1}/{iterations}")
                training_sample = sampling_func(seed=iteration, N=train_size)

                for n_comp in n_components_grid:
                    print(f"  >> Fitting parameters for n_components = {n_comp}")

                    # 1. STRUCTURED MODELS (DPMSemiparametricBN)
                    spbn_cavi = base_spbn.clone()
                    cavi_args = {n: pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp)) for n, c in node_types if isinstance(c, pb.CKDEType)}
                    t0 = time.time(); spbn_cavi.fit(training_sample, pb.Arguments(cavi_args)); spbn_cavi_train_time = time.time() - t0

                    spbn_dpcavi = base_spbn.clone()
                    dpcavi_args = {n: pb.Kwargs(inference_method=pb.DPCAVI(n_components=n_comp)) for n, c in node_types if isinstance(c, pb.CKDEType)}
                    t0 = time.time(); spbn_dpcavi.fit(training_sample, pb.Arguments(dpcavi_args)); spbn_dpcavi_train_time = time.time() - t0

                    # 2. STANDALONE MODELS ("DPM without nothing")
                    dpm_cavi = pb.DPM(nodes, pb.CAVI(n_components=n_comp))
                    t0 = time.time(); dpm_cavi.fit(training_sample); dpm_cavi_train_time = time.time() - t0

                    dpm_dpcavi = pb.DPM(nodes, pb.DPCAVI(n_components=n_comp))
                    t0 = time.time(); dpm_dpcavi.fit(training_sample); dpm_dpcavi_train_time = time.time() - t0

                    # 3. VALIDATION & METRICS
                    for val_size in validation_sizes:
                        validation_sample = sampling_func(seed=1000 + iteration, N=val_size)
                        true_slogl = float(np.sum(validation_sample.apply(log_density_func, axis=1).values))

                        t0 = time.time(); spbn_cavi_slogl = spbn_cavi.slogl(validation_sample); spbn_cavi_time = time.time() - t0
                        t0 = time.time(); spbn_dpcavi_slogl = spbn_dpcavi.slogl(validation_sample); spbn_dpcavi_time = time.time() - t0
                        
                        t0 = time.time(); dpm_cavi_slogl = dpm_cavi.slogl(validation_sample); dpm_cavi_time = time.time() - t0
                        t0 = time.time(); dpm_dpcavi_slogl = dpm_dpcavi.slogl(validation_sample); dpm_dpcavi_time = time.time() - t0

                        result = {
                            'iteration': iteration, 'structure_size': structure_size, 
                            'density_level': density_level, 'training_size': train_size, 
                            'validation_size': val_size, 'n_components': n_comp,
                            
                            'SPBN_CAVI_train_time': round(spbn_cavi_train_time, 4), 'SPBN_DPCAVI_train_time': round(spbn_dpcavi_train_time, 4),
                            'DPM_CAVI_train_time': round(dpm_cavi_train_time, 4), 'DPM_DPCAVI_train_time': round(dpm_dpcavi_train_time, 4),
                            
                            'SPBN_CAVI_time_us': round(spbn_cavi_time * 1e6, 2), 'SPBN_DPCAVI_time_us': round(spbn_dpcavi_time * 1e6, 2),
                            'DPM_CAVI_time_us': round(dpm_cavi_time * 1e6, 2), 'DPM_DPCAVI_time_us': round(dpm_dpcavi_time * 1e6, 2),
                            
                            'SPBN_CAVI_slogl_err': round(abs(spbn_cavi_slogl - true_slogl), 4), 'SPBN_DPCAVI_slogl_err': round(abs(spbn_dpcavi_slogl - true_slogl), 4),
                            'DPM_CAVI_slogl_err': round(abs(dpm_cavi_slogl - true_slogl), 4), 'DPM_DPCAVI_slogl_err': round(abs(dpm_dpcavi_slogl - true_slogl), 4)
                        }
                        structure_train_results.append(result)

                os.makedirs(os.path.dirname(results_csv), exist_ok=True)
                pd.DataFrame(structure_train_results).to_csv(results_csv, index=False)

print("\n🎉 HIGH VOLUME EXPERIMENTS COMPLETED SUCCESSFULLY!")
