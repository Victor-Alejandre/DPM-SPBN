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
systematic grid search across two initial network structure types (all nodes 
initialized as 'Gaussian' vs. all nodes initialized as 'NonParametric') and all 
four hyperparameter combinations of internal cross-validation folds 
(k_fold in [5, 10]) used for scoring candidate graphs and search patience 
(patience in [0, 5]) used during the hill-climbing process.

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
All datasets are evaluated using all four methods (NR, UCV, SPBN_CAVI, and 
SPBN_GPCAVI), with the sole exception of 'casp'. Because evaluating every candidate 
graph with Unbiased Cross-Validation (UCV) during hill-climbing structure search 
becomes computationally intractable on 'casp', UCV is skipped for that dataset while 
NR, SPBN_CAVI, and SPBN_GPCAVI are still executed in full.
"""

import os
import gc
import time
import warnings
import pandas as pd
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
GRID_N_COMPONENTS = [20]     # Initial components allocated to Dirichlet Process Mixtures.

# Two initial node type assignments for the empty starting graph.
TYPE_MODES = ['Gaussian', 'NonParametric']

# Core SPBN methods evaluated.
METHODS = ['NR', 'UCV', 'SPBN_CAVI', 'SPBN_GPCAVI']

# Datasets where UCV is omitted due to computational intractability.
SKIP_UCV_DATASETS = ['casp']


# ==============================================================================
# 2. DATASET LOADER & CLEANING HELPERS
# ==============================================================================
def report_cleaning(name, raw_df, proc_df):
    """Prints a summary flagging whether rows or variables were reduced during preprocessing."""
    raw_rows, raw_cols = raw_df.shape
    proc_rows, proc_cols = proc_df.shape
    rows_reduced = proc_rows < raw_rows
    vars_reduced = proc_cols < raw_cols
    dropped_cols = [c for c in raw_df.columns if c not in proc_df.columns]

    print(f"[PREPROCESSING FLAG] {name}")
    print(f"  Shape        : {raw_df.shape} -> {proc_df.shape}")
    print(f"  Rows reduced : {rows_reduced} (removed {raw_rows - proc_rows} rows)")
    print(f"  Vars reduced : {vars_reduced} (removed {raw_cols - proc_cols} cols: {dropped_cols if dropped_cols else 'None'})")


def find_htru2_file():
    """Finds the HTRU_2 file regardless of directory spelling or extension (.csv, .data, or none)."""
    candidates = [
        'uci_datasets/hrtu2/HTRU_2.csv',
        'uci_datasets/hrtu2/HTRU_2.data',
        'uci_datasets/hrtu2/HTRU_2',
        'uci_datasets/htru2/HTRU_2.csv',
        'uci_datasets/htru2/HTRU_2.data',
        'uci_datasets/htru2/HTRU_2',
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Could not find HTRU_2 file in any of: {candidates}")


def load_all_datasets():
    """
    Loads, cleans, and standardizes all available real-world UCI datasets into a 
    dictionary. Removes IDs, discrete/low-cardinality columns, class labels, 
    and ensures float64 numeric types.
    """
    datasets = {}

    # Glass Identification
    try:
        col = ['ID', "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "class"]
        raw = pd.read_csv('uci_datasets/glass_identification/glass.data', sep=',', header=None, names=col)
        proc = raw.drop(columns=['ID', 'class']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('glass', raw, proc)
        datasets['glass'] = proc
    except Exception as e:
        print(f"Skipping Glass: {e}")

    # QSAR Aquatic
    try:
        raw = pd.read_csv('uci_datasets/qsar_aquatic_toxicity/qsar_aquatic_toxicity.csv', sep=';', header=None)
        raw.columns = ['TPSA(Tot)', 'SAacc', 'H-050', 'MLOGP', 'RDCHI', 'GATS1p', 'nN', 'C-040', 'LC50']
        proc = raw.drop(columns=['nN', 'H-050', 'C-040']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('qsar_aquatic', raw, proc)
        datasets['qsar_aquatic'] = proc
    except Exception as e:
        print(f"Skipping QSAR Aquatic: {e}")

    # QSAR Fish Toxicity (Corrected: drop discrete count descriptors 'NdsCH' and 'NdssC')
    try:
        col = ["CIC0", "SM1_Dz(Z)", "GATS1i", "NdsCH", "NdssC", "MLOGP", "LC50 [-LOG(mol/L)]"]
        raw = pd.read_csv('uci_datasets/qsar_fish_toxicity/qsar_fish_toxicity.csv', sep=';', names=col)
        proc = raw.drop(columns=['NdsCH', 'NdssC']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('qsar_fish', raw, proc)
        datasets['qsar_fish'] = proc
    except Exception as e:
        print(f"Skipping QSAR Fish: {e}")

    # Ionosphere (Corrected: drop attr_0 and attr_1 instead of attr_1 and attr_2)
    try:
        col = [f'attr_{i}' for i in range(34)] + ['class']
        raw = pd.read_csv('uci_datasets/ionosphere/ionosphere.data', names=col)
        proc = raw.drop(columns=['class', 'attr_0', 'attr_1']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('ionosphere', raw, proc)
        datasets['ionosphere'] = proc
    except Exception as e:
        print(f"Skipping Ionosphere: {e}")

    # Yeast (Corrected: also drop discrete/low-cardinality 'erl' and 'pox', and duplicate rows)
    try:
        col = ["Sequence Name", "mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc", 'class']
        raw = pd.read_csv('uci_datasets/yeast/yeast.data', sep=r'\s+', header=None, names=col)
        proc = (
            raw.drop(columns=["Sequence Name", 'class', 'erl', 'pox'])
            .astype('float64')
            .dropna()
            .drop_duplicates()
            .reset_index(drop=True)
        )
        report_cleaning('yeast', raw, proc)
        datasets['yeast'] = proc
    except Exception as e:
        print(f"Skipping Yeast: {e}")

    # Wine Quality (Corrected: drop discrete target 'quality' and duplicate rows)
    try:
        raw = pd.read_csv('uci_datasets/wine_quality/winequality-white.csv', sep=';')
        proc = (
            raw.astype({c: 'float64' for c in raw.select_dtypes(include='number').columns})
            .drop(columns=['quality'])
            .dropna()
            .drop_duplicates()
            .reset_index(drop=True)
        )
        report_cleaning('wine_quality', raw, proc)
        datasets['wine_quality'] = proc
    except Exception as e:
        print(f"Skipping Wine Quality: {e}")

    # Magic Gamma
    try:
        col = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1', 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
        raw = pd.read_csv('uci_datasets/magic_gamma/magic04.data', header=None, sep=',', names=col)
        proc = raw.drop(columns=['class']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('magic_gamma', raw, proc)
        datasets['magic_gamma'] = proc
    except Exception as e:
        print(f"Skipping Magic Gamma: {e}")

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

        raw = pd.read_csv('uci_datasets/breast_cancer/wdbc.data', header=None, names=col)
        proc = raw.drop(columns=["id", "diagnosis"]).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('breast_cancer', raw, proc)
        datasets['breast_cancer'] = proc
    except Exception as e:
        print(f"Skipping Breast Cancer: {e}")

    # Travel Ratings
    try:
        raw = pd.read_csv('uci_datasets/travel_ratings/google_review_ratings.csv')
        proc = raw.drop(columns=['User', 'Unnamed: 25']).drop_duplicates()

        # Helper function to strip non-numeric characters from user ratings
        def clean_and_convert(series):
            return pd.to_numeric(series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')

        proc = proc.apply(clean_and_convert).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('travel_ratings', raw, proc)
        datasets['travel_ratings'] = proc
    except Exception as e:
        print(f"Skipping Travel Ratings: {e}")

    # Waveform Noise
    try:
        col = [f"attr{i}" for i in range(1, 41)] + ['class']
        raw = pd.read_csv('uci_datasets/waveform/waveform_noise.data', names=col)
        proc = raw.drop(columns=['class'])
        proc = (
            proc.astype({c: 'float64' for c in proc.select_dtypes(include='number').columns})
            .dropna()
            .reset_index(drop=True)
        )
        report_cleaning('waveform', raw, proc)
        datasets['waveform'] = proc
    except Exception as e:
        print(f"Skipping Waveform: {e}")

    # CASP (Physicochemical Properties of Protein Tertiary Structure)
    try:
        raw = pd.read_csv('uci_datasets/physicochemical/casp.csv')
        num_cols = raw.select_dtypes(include='number').columns
        proc = (
            raw[num_cols]
            .drop(columns=['F5'])
            .astype('float64')
            .dropna()
            .drop_duplicates()
            .reset_index(drop=True)
        )
        report_cleaning('casp', raw, proc)
        datasets['casp'] = proc
    except Exception as e:
        print(f"Skipping CASP: {e}")

    # HTRU2 (Pulsar Candidates)
    try:
        htru_path = find_htru2_file()
        col = [
            'mean_ip', 'std_ip', 'kurtosis_ip', 'skewness_ip',
            'mean_dm_snr', 'std_dm_snr', 'kurtosis_dm_snr', 'skewness_dm_snr',
            'class'
        ]
        raw = pd.read_csv(htru_path, sep=',', header=None, names=col)
        proc = raw.drop(columns=['class']).astype('float64').dropna().reset_index(drop=True)
        report_cleaning('htru2', raw, proc)
        datasets['htru2'] = proc
    except Exception as e:
        print(f"Skipping HTRU2: {e}")

    return datasets


# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================
def get_node_types_list(nodes, type_mode, method_category):
    """
    Generates a list of initial (node, CPD_Type) pairs to seed the empty starting graph.
    The Hill-Climbing algorithm evaluates adding edges and mutating these node types dynamically.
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

    # KFold handles the outer cross-validation splitting to evaluate out-of-sample performance.
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=1)

    # Initialize generic operators for structural search.
    # ArcOperatorSet manages edge addition/removal/reversal.
    # ChangeNodeTypeSet manages toggling nodes between Gaussian and Nonparametric assumptions.
    operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
    hc = pb.GreedyHillClimbing()

    results_csv_path = os.path.join(OUTPUT_PATH, "all_pipeline_results.csv")

    print(f"\nLoaded {len(datasets)} dataset(s): {list(datasets.keys())}\n")

    # Iterate through all available real-world datasets.
    for df_name, current_df in datasets.items():

        n_rows, n_cols = current_df.shape
        mem_mb = current_df.memory_usage(deep=True).sum() / (1024 ** 2)

        print(f"\n{'='*60}")
        print(f"Running Dataset: {df_name}")
        print(f"  Shape        : {n_rows} rows x {n_cols} columns")
        print(f"  Memory usage : {mem_mb:.2f} MB")
        print(f"{'='*60}")

        columns = list(current_df.columns)

        # Outer loop: K-Fold cross-validation to get train/test splits.
        for fold_idx, (train_index, test_index) in enumerate(kf.split(current_df)):
            X_train, X_test = current_df.iloc[train_index], current_df.iloc[test_index]

            print(f"\n--- {df_name} | Fold {fold_idx + 1}/{N_SPLITS} | "
                  f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows ---")

            for method in METHODS:
                # Skip UCV on datasets where full UCV structure search is intractable (e.g., CASP).
                if method == 'UCV' and df_name in SKIP_UCV_DATASETS:
                    print(f"Skipping UCV for {df_name} | Fold {fold_idx} (excluded due to computational cost).")
                    continue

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

                                est_model = None
                                score_obj = None
                                current_start = None
                                args_obj = None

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
                                    # Depending on the method, we utilize specialized estimation and fitting functions.
                                    if method == 'NR':
                                        # Standard Hill-Climbing using Normal Reference for both search and parameter fitting.
                                        est_model = hc.estimate(
                                            operators=operators, score=score_obj,
                                            start=current_start, epsilon=0.01, patience=patience
                                        )
                                        est_model.fit(X_train)

                                    elif method == 'UCV':
                                        # Standard UCV strategy: `estimate_wbm` uses UCV throughout both the
                                        # exhaustive structural search AND final parameter fitting.
                                        ucv_selector = pb.UCV()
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
                                    # Evaluate the learned structure and parameters against the held-out test fold.
                                    slog = float(est_model.slogl(X_test))

                                    # --------------------------------------------------
                                    # MODEL SAVING & METRICS LOGGING
                                    # --------------------------------------------------
                                    comp_str = f"_c{n_comp}" if n_comp != -1 else ""
                                    net_file = os.path.join(
                                        OUTPUT_PATH,
                                        f"{NetworkClass.__name__}_{method}_{t_mode}"
                                        f"_k{k_cv}_p{patience}{comp_str}_{df_name}_{fold_idx}"
                                    )
                                    est_model.save(net_file, include_cpd=True)

                                    new_result = pd.DataFrame([{
                                        'dataset': df_name,
                                        'n_rows': n_rows,
                                        'n_cols': n_cols,
                                        'fold': fold_idx,
                                        'initial_network': t_mode,
                                        'learning_method': method,
                                        'k_fold': k_cv,
                                        'patience': patience,
                                        'n_components': n_comp if n_comp != -1 else 'N/A',
                                        'log_likelihood': slog,
                                        'time': total_time
                                    }])

                                    # Append incrementally to the CSV so partial results are safe against crashes.
                                    file_exists = os.path.isfile(results_csv_path)
                                    new_result.to_csv(results_csv_path, mode='a', header=not file_exists, index=False)

                                except Exception as e:
                                    print(f"  [ERROR] Failed on {run_desc}: {e}")

                                finally:
                                    # Clear objects tying up C++ backend memory
                                    del est_model, score_obj, current_start, args_obj
                                    gc.collect()

    print("\n🎉 ALL REAL-WORLD UCI PIPELINE EXPERIMENTS COMPLETED SUCCESSFULLY!")