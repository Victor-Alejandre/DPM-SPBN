"""
Structure Learning and CPD Evaluation on Real UCI Datasets
==========================================================

This script conducts structure learning experiments using real-world, multivariate 
datasets sourced from the UCI Machine Learning Repository. 

Unlike synthetic experiments where a ground-truth Directed Acyclic Graph (DAG) 
is known, real-world data lacks an underlying reference structure. Consequently, 
we cannot evaluate models using structural metrics like the Structural Hamming 
Distance (SHD). Instead, we rely on K-Fold cross-validation, measuring the 
out-of-sample predictive capability of the learned Bayesian Networks by computing 
the log-likelihood on held-out test folds.

To accurately reflect practical machine learning workflows, the script executes a 
systematic grid search over key structure learning hyperparameters—specifically, 
the internal cross-validation folds used for scoring candidate graphs and the 
search patience used during the hill-climbing process. 

Methodology and Evaluated Models:
---------------------------------
The experiments focus on evaluating different Conditional Probability Distribution (CPD) 
learning methodologies within the framework of Semiparametric Bayesian Networks (SPBNs). 
We compare two main approaches for modeling the nonparametric continuous nodes:

1. Kernel Density Estimation (KDE) approaches: 
   These use classical bandwidth selectors. We evaluate Normal Reference (NR) and 
   Unbiased Cross-Validation (UCV).
2. Dirichlet Process Mixture (DPM) approaches: 
   These maintain the conditional network structure but substitute the nonparametric 
   CPD learners with mixture models, inferred via Coordinate Ascent Variational 
   Inference (CAVI) and Dirichlet Prior CAVI (GPCAVI).

Handling Large Datasets:
------------------------
For computationally heavy datasets (e.g., 'gas_emission' and 'metropt'), evaluating 
every candidate graph using Unbiased Cross-Validation (UCV) during the hill-climbing 
structure search phase becomes intractable. To maintain scalability, these specific 
datasets utilize a blended 'NR_UCV' approach when the UCV method is queued. 

This hybrid approach leverages the computationally cheaper Normal Reference (NR) method 
to navigate the search space and learn the structure. Once the optimal graph structure 
is found, it applies the more rigorous UCV bandwidth selection exclusively for the final 
parameter fitting phase.
"""

import os
import gc
import sys
import time
import warnings
import pandas as pd
import numpy as np
import pybnesian as pb
from sklearn.model_selection import KFold


# Ignore warnings (such as deprecation warnings) to keep the experiment logs clean.
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. EXPERIMENT CONFIGURATION & GRIDS
# ==============================================================================
OUTPUT_PATH = 'pipeline_results'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Grid parameters for robust evaluation and structural recovery tuning.
N_SPLITS = 10                # 10-Fold Cross-Validation for the outer evaluation loop.
GRID_K_FOLD = [5, 10]        # Folds used internally by ValidatedLikelihood for graph scoring.
GRID_PATIENCE = [0, 5]       # Patience used by GreedyHillClimbing to escape local optima.
GRID_N_COMPONENTS = [20] # Initial components allocated to Dirichlet Process Mixtures.

# Initial node type assignments for the empty starting graph.
TYPE_MODES = ['Gaussian', 'NonParametric'] 

# Core SPBN methods evaluated. 
METHODS = ['NR', 'UCV', 'SPBN_CAVI', 'SPBN_GPCAVI']


# ==============================================================================
# 2. DATASET LOADER
# ==============================================================================
def load_all_datasets():
    """
    Loads, cleans, and standardizes all available real-world UCI datasets into a 
    dictionary. Removes IDs, class labels, and ensures numeric types[cite: 3].
    """
    datasets = {}

    # Glass Identification
    try:
        col = ['ID', "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "class"]
        df = pd.read_csv('uci_datasets/glass_identification/glass.data', sep=',', header=None, names=col)
        datasets['glass'] = df.drop(columns=['ID', 'class']).dropna()
    except Exception as e: print(f"Skipping Glass: {e}")

    # QSAR Aquatic
    try:
        df = pd.read_csv('uci_datasets/qsar_aquatic_toxicity/qsar_aquatic_toxicity.csv', sep=';', header=None)
        df.columns = ['TPSA(Tot)', 'SAacc', 'H-050', 'MLOGP', 'RDCHI', 'GATS1p', 'nN', 'C-040', 'LC50']
        datasets['qsar_aquatic'] = df.drop(columns=['nN', 'H-050', 'C-040']).dropna()
    except Exception as e: print(f"Skipping QSAR Aquatic: {e}")

    # QSAR Fish Toxicity
    try:
        col = ["CIC0", "SM1_Dz(Z)", "GATS1i", "NdsCH", "NdssC", "MLOGP", "LC50 [-LOG(mol/L)]"]
        df = pd.read_csv('uci_datasets/qsar_fish_toxicity/qsar_fish_toxicity.csv', sep=';', names=col)
        datasets['qsar_fish'] = df.astype('float64').dropna()
    except Exception as e: print(f"Skipping QSAR Fish: {e}")

    # Ionosphere
    try:
        col = [f'attr_{i}' for i in range(34)] + ['class']
        df = pd.read_csv('uci_datasets/ionosphere/ionosphere.data', names=col)
        datasets['ionosphere'] = df.drop(columns=['class', 'attr_1', 'attr_2']).astype('float64').dropna()
    except Exception as e: print(f"Skipping Ionosphere: {e}")

    # Yeast
    try:
        col = ["Sequence Name", "mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc", 'class']
        df = pd.read_csv('uci_datasets/yeast/yeast.data', sep=r'\s+', header=None, names=col)
        datasets['yeast'] = df.drop(columns=["Sequence Name", 'class']).dropna()
    except Exception as e: print(f"Skipping Yeast: {e}")

    # Wine Quality
    try:
        df = pd.read_csv('uci_datasets/wine_quality/winequality-white.csv', sep=';')
        datasets['wine_quality'] = df.astype({col: 'float64' for col in df.select_dtypes(include='number').columns}).dropna()
    except Exception as e: print(f"Skipping Wine Quality: {e}")

    # Magic Gamma
    try:
        col = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1', 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
        df = pd.read_csv('uci_datasets/magic_gamma/magic04.data', header=None, sep=',', names=col)
        datasets['magic_gamma'] = df.drop(columns=['class']).astype('float64').dropna()
    except Exception as e: print(f"Skipping Magic Gamma: {e}")

    # Breast Cancer (WDBC)
    try:
        base_features = [
            "radius", "texture", "perimeter", "area", "smoothness",
            "compactness", "concavity", "concave points", "symmetry", "fractal dimension"
        ]
        features_mean = [f"{f}_mean" for f in base_features]
        features_se = [f"{f}_se" for f in base_features]
        features_worst = [f"{f}_worst" for f in base_features]
        col = ["id", "diagnosis"] + features_mean + features_se + features_worst
        
        df = pd.read_csv('uci_datasets/breast_cancer/wdbc.data', header=None, names=col)
        datasets['breast_cancer'] = df.drop(columns=["id", "diagnosis"]).dropna()
        datasets['breast_cancer'] = datasets['breast_cancer'].astype('float64')
    except Exception as e: 
        print(f"Skipping Breast Cancer: {e}")

    # Travel Ratings
    try:
        df = pd.read_csv('uci_datasets/travel_ratings/google_review_ratings.csv')
        df = df.drop(columns=['User', 'Unnamed: 25'])
        df = df.drop_duplicates()

        # Helper function to strip non-numeric characters from user ratings
        def clean_and_convert(series):
            return pd.to_numeric(series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')

        df = df.apply(clean_and_convert)
        datasets['travel_ratings'] = df.dropna()
    except Exception as e: print(f"Skipping Travel Ratings: {e}")

    # Waveform Noise
    try:
        col = [f"attr{i}" for i in range(1, 41)] + ['class']
        df = pd.read_csv('uci_datasets/waveform/waveform_noise.data', names=col)
        df = df.drop(columns=['class'])
        datasets['waveform'] = df.astype({c: 'float64' for c in df.select_dtypes(include='number').columns}).dropna()
    except Exception as e: print(f"Skipping Waveform: {e}")

    # Gas Turbine Emission
    try:
        gas_df = pd.read_csv('uci_datasets/gas_turbine_emission/gt_2011.csv', sep=",")
        gas_df = gas_df.astype({col: 'float64' for col in gas_df.select_dtypes(include='number').columns})

        # Concatenate multiple years into a single dataframe
        for year in [2012, 2013, 2014]:
            temp_df = pd.read_csv(f'uci_datasets/gas_turbine_emission/gt_{year}.csv', sep=",")
            gas_df = pd.concat([gas_df, temp_df], ignore_index=True)
            
        datasets['gas_emission'] = gas_df.astype('float64').dropna()
    except Exception as e: 
        print(f"Skipping Gas Turbine: {e}")

    # MetroPT-3
    try:
        df = pd.read_csv('uci_datasets/metropt/metropt.csv')
        df = df.drop(['Unnamed: 0', 'timestamp'], axis=1)
        df = df.astype({c: 'float64' for c in df.select_dtypes(include='number').columns})

        # Remove columns with almost no variance/uniqueness to prevent singular matrices
        threshold = 10
        few_unique_columns = df.columns[df.nunique() < threshold]
        df = df.drop(columns=few_unique_columns)
        df = df.dropna()
        
        # Subsample to 50k to maintain reasonable experiment runtimes
        datasets['metropt'] = df.sample(n=50000, random_state=50000)
    except Exception as e: print(f"Skipping MetroPT-3: {e}")

    return datasets


# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================
def get_node_types_list(nodes, type_mode, method_category):
    """
    Generates a list of initial (node, CPD_Type) pairs to seed the empty starting graph.
    The Hill-Climbing algorithm evaluates adding edges and mutating these node types dynamically[cite: 3].
    """
    type_list = []
    # DPM models utilize CDPMType; classical SPBN utilizes CKDEType.
    np_class = pb.CDPMType() if method_category == 'DPM' else pb.CKDEType()
    gauss_class = pb.LinearGaussianCPDType()
    
    for node in nodes:
        t = gauss_class if type_mode == 'Gaussian' else np_class
        type_list.append((node, t))
    return type_list


# ==============================================================================
# 4. MAIN EXPERIMENT EXECUTION LOOP
# ==============================================================================
if __name__ == '__main__':
    # Load all available UCI datasets into memory
    datasets = load_all_datasets()
    
    # KFold handles the outer cross-validation splitting to evaluate out-of-sample performance[cite: 3].
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=1)
    
    # Initialize generic operators for structural search.
    # ArcOperatorSet manages edge addition/removal/reversal.
    # ChangeNodeTypeSet manages toggling nodes between Gaussian and Nonparametric assumptions[cite: 3].
    operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
    hc = pb.GreedyHillClimbing()
    
    results_csv_path = f"{OUTPUT_PATH}/all_pipeline_results.csv"
    experiment_results = []

    print(f"\nLoaded {len(datasets)} dataset(s): {list(datasets.keys())}\n")

    # Iterate through all available real-world datasets[cite: 3].
    for df_name, current_df in datasets.items():
        
        n_rows, n_cols = current_df.shape
        mem_mb = current_df.memory_usage(deep=True).sum() / (1024 ** 2)

        print(f"\n{'='*60}")
        print(f"Running Dataset: {df_name}")
        print(f"  Shape        : {n_rows} rows x {n_cols} columns")
        print(f"  Memory usage : {mem_mb:.2f} MB")
        print(f"{'='*60}")

        columns = list(current_df.columns)
        
        fold_idx = 0
        
        # Outer loop: K-Fold cross-validation to get train/test splits.
        for train_index, test_index in kf.split(current_df):
            X_train, X_test = current_df.iloc[train_index], current_df.iloc[test_index]

            print(f"\n--- {df_name} | Fold {fold_idx + 1}/{N_SPLITS} | "
                  f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows ---")
            
            for method in METHODS:
                # Group methods into categories to establish correct search grids and node types
                if method in ['NR', 'UCV']:
                    # Standard SPBN methods perform structural search over folds and patience 
                    # but do not utilize Dirichlet components.
                    type_modes_to_run = TYPE_MODES
                    k_folds_to_run = GRID_K_FOLD
                    patiences_to_run = GRID_PATIENCE
                    comps_to_run = [-1] 
                    method_cat = 'Standard'
                else: 
                    # DPM-based SPBN methods evaluate structural grids AND mixture component grids.
                    type_modes_to_run = TYPE_MODES
                    k_folds_to_run = GRID_K_FOLD
                    patiences_to_run = GRID_PATIENCE
                    comps_to_run = GRID_N_COMPONENTS
                    method_cat = 'DPM'
                
                for t_mode in type_modes_to_run:
                    
                    # Construct the initial empty graph to seed the search algorithm.
                    init_types = get_node_types_list(columns, t_mode, method_cat)
                    if method_cat == 'DPM':
                        start_network = pb.DPMSemiparametricBN(columns, arcs=[], node_types=init_types)
                        NetworkClass = pb.DPMSemiparametricBN
                    else:
                        start_network = pb.SemiparametricBN(columns, arcs=[], node_types=init_types)
                        NetworkClass = pb.SemiparametricBN

                    for k_cv in k_folds_to_run:
                        for patience in patiences_to_run:
                            for n_comp in comps_to_run:
                                run_desc = (f"{df_name} | Fold {fold_idx} | {method} | {t_mode} | "
                                            f"k={k_cv} | p={patience} | c={n_comp}")
                                print(f"Running: {run_desc}")

                                try:
                                    # --------------------------------------------------
                                    # SETUP: Scoring Object and Arguments
                                    # --------------------------------------------------
                                    # We use internal cross-validation (ValidatedLikelihood) to score candidate 
                                    # graphs during the Hill-Climbing search.
                                    if method in ['NR', 'UCV']:
                                        score_obj = pb.ValidatedLikelihood(X_train, seed=10, k=k_cv)
                                        args_obj = None
                                        
                                    elif method in ['SPBN_CAVI', 'SPBN_GPCAVI']:
                                        dpm_args = {}
                                        cdpm_ref = pb.CDPMType()

                                        # Map the Variational Inference method to all nonparametric nodes
                                        for node_name in columns:
                                            dict_key = (node_name, cdpm_ref) 
                                            if method == 'SPBN_CAVI':
                                                dpm_args[dict_key] = pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp))
                                            else:
                                                dpm_args[dict_key] = pb.Kwargs(inference_method=pb.GPCAVI(n_components=n_comp))

                                        args_obj = pb.Arguments(dpm_args) if dpm_args else pb.Arguments()
                                        score_obj = pb.ValidatedLikelihood(X_train, seed=10, k=k_cv, construction_args=args_obj)

                                    current_start = start_network.clone()
                                    t_0 = time.time()

                                    # --------------------------------------------------
                                    # STAGE 1: Structure Search & STAGE 2: Parameter Fitting
                                    # --------------------------------------------------
                                    # Depending on the method, we utilize specialized estimation and fitting functions[cite: 3].
                                    logged_method = method
                                    
                                    if method == 'NR':
                                        # Standard Hill-Climbing using Normal Reference for both search and parameter fitting.
                                        est_model = hc.estimate(
                                            operators=operators, score=score_obj,
                                            start=current_start, epsilon=0.01, patience=patience
                                        )
                                        est_model.fit(X_train)
                                        
                                    elif method == 'UCV':
                                        # UCV requires a specific bandwidth selector object passed to both estimation and fitting.
                                        ucv_selector = pb.UCV()
                                        
                                        # --- COMPUTATIONAL ADAPTATION FOR MASSIVE DATASETS ---
                                        # Running standard UCV bandwidth selection during the exhaustive Hill-Climbing
                                        # search on massive datasets is computationally prohibitive due to the volume 
                                        # of candidate graphs evaluated. 
                                        # Therefore, we substitute a blended 'NR_UCV' strategy:
                                        if df_name in ['gas_emission', 'metropt']:
                                            # 1. Structure Learning Phase: Use Normal Reference (NR). 
                                            # By invoking standard `hc.estimate`, the algorithm defaults to the score_obj 
                                            # logic which uses the computationally lighter NR method to lock in the final structure.
                                            est_model = hc.estimate(
                                                operators=operators, score=score_obj,
                                                start=current_start, epsilon=0.01, patience=patience
                                            )
                                            # 2. Parameter Fitting Phase: Use UCV. 
                                            # Once the final graph architecture is decided, we execute `fit_wbm` passing 
                                            # the UCV selector to fit the exact parameters more rigorously.
                                            est_model.fit_wbm(X_train, ucv_selector)
                                            
                                            # Log this run distinctly in the CSV so we know this adaptation occurred
                                            logged_method = 'NR_UCV'
                                        else:
                                            # Standard UCV strategy: `estimate_wbm` uses UCV throughout both the 
                                            # exhaustive structural search AND final parameter fitting.
                                            est_model = hc.estimate_wbm(
                                                operators=operators, score=score_obj,
                                                start=current_start, epsilon=0.01, patience=patience, 
                                                m_bselector=ucv_selector
                                            )
                                            est_model.fit_wbm(X_train, ucv_selector)
                                        
                                    elif method in ['SPBN_CAVI', 'SPBN_GPCAVI']:
                                        # DPM variants pass their constructed inference arguments to the base search and fit methods.
                                        est_model = hc.estimate(
                                            operators=operators, score=score_obj,
                                            start=current_start, epsilon=0.01, patience=patience
                                        )
                                        est_model.fit(X_train, args_obj)

                                    total_time = time.time() - t_0
                                    
                                    # --------------------------------------------------
                                    # EVALUATION
                                    # --------------------------------------------------
                                    # Evaluate the learned structure and parameters against the held-out test fold[cite: 3].
                                    slog = float(est_model.slogl(X_test))
                                    
                                    # --------------------------------------------------
                                    # MODEL SAVING & METRICS LOGGING
                                    # --------------------------------------------------
                                    comp_str = f"_c{n_comp}" if n_comp != -1 else ""
                                    net_file = (f"{OUTPUT_PATH}/{NetworkClass.__name__}_{logged_method}_{t_mode}"
                                                f"_k{k_cv}_p{patience}{comp_str}_{df_name}_{fold_idx}")
                                    est_model.save(net_file, include_cpd=True)

                                    # Clear objects tying up C++ backend memory
                                    del score_obj, current_start

                                    new_result = pd.DataFrame([{
                                        'dataset': df_name,
                                        'n_rows': n_rows,
                                        'n_cols': n_cols,
                                        'fold': fold_idx,
                                        'initial_network': t_mode,
                                        'learning_method': logged_method,
                                        'k_fold': k_cv,
                                        'patience': patience,
                                        'n_components': n_comp if n_comp != -1 else 'N/A',
                                        'log_likelihood': slog,
                                        'time': total_time
                                    }])
                                    
                                    # Append incrementally to the CSV so partial results are safe against crashes.
                                    file_exists = os.path.isfile(results_csv_path)
                                    new_result.to_csv(results_csv_path, mode='a', header=not file_exists, index=False)

                                    del est_model
                                    gc.collect()

                                except Exception as e:
                                    print(f"  [ERROR] Failed on {run_desc}: {e}")
                                    if 'est_model' in locals(): del est_model
                                    if 'score_obj' in locals(): del score_obj
                                    if 'current_start' in locals(): del current_start
                                    gc.collect()

            fold_idx += 1

    print("\n🎉 ALL REAL-WORLD UCI PIPELINE EXPERIMENTS COMPLETED SUCCESSFULLY!")