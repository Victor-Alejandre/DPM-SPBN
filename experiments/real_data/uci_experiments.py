import os
import gc
import time
import pandas as pd
import numpy as np
import pybnesian as pb
from sklearn.model_selection import KFold
import warnings

warnings.filterwarnings('ignore')

# ========================================
# 1. CONFIGURATION
# ========================================
OUTPUT_PATH = 'pipeline_results'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Grid parameters
N_SPLITS = 10
GRID_N_COMPONENTS = [10, 20] # For CAVI/DPCAVI
GRID_K_FOLD = [5, 10]        # k used by ValidatedLikelihood's internal cross-validation
GRID_PATIENCE = [0, 5]       # patience used by GreedyHillClimbing during structure search
METHODS = ['hc_nr', 'hc_ucv', 'SPBN_CAVI', 'SPBN_DPCAVI']
TYPE_MODES = ['Gaussian', 'NonParametric'] # Replaces G_0 and G_1 conceptually

# ========================================
# 2. DATASET LOADER
# ========================================
def load_all_datasets():
    """Loads all available datasets into a dictionary."""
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
        # 1. Define the 10 base features computed for each cell nucleus
        base_features = [
            "radius", "texture", "perimeter", "area", "smoothness",
            "compactness", "concavity", "concave points", "symmetry", "fractal dimension"
        ]
        
        # 2. Generate the 30 feature names (mean, standard error, and worst) 
        # based on the layout described in the attribute information
        features_mean = [f"{f}_mean" for f in base_features]
        features_se = [f"{f}_se" for f in base_features]
        features_worst = [f"{f}_worst" for f in base_features]
        
        # 3. Combine them into the final 32 column list
        col = ["id", "diagnosis"] + features_mean + features_se + features_worst
        
        # 4. Load the dataset (Make sure to update the path to point to your new wdbc.data file)
        df = pd.read_csv('uci_datasets/breast_cancer/wdbc.data', header=None, names=col)
        
        # 5. Drop the ID and target columns to match your previous pipeline's behavior
        datasets['breast_cancer'] = df.drop(columns=["id", "diagnosis"]).dropna()
        datasets['breast_cancer'] = datasets['breast_cancer'].astype('float64')
        
        print(datasets['breast_cancer'].head())
    except Exception as e: 
        print(f"Skipping Breast Cancer: {e}")

    # Travel Ratings
    try:
        df = pd.read_csv('uci_datasets/travel_ratings/google_review_ratings.csv')
        df = df.drop(columns=['User', 'Unnamed: 25'])

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Function to clean and convert columns to float
        def clean_and_convert(series):
            return pd.to_numeric(series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce')

        # Apply conversion to all columns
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

        for year in [2012, 2013, 2014]:
            temp_df = pd.read_csv(f'uci_datasets/gas_turbine_emission/gt_{year}.csv', sep=",")
            gas_df = pd.concat([gas_df, temp_df], ignore_index=True)
            
        # Convert to float
        datasets['gas_emission'] = gas_df.astype('float64').dropna()
    except Exception as e: 
        print(f"Skipping Gas Turbine: {e}")

    # MetroPT-3
    try:
        
        df = pd.read_csv('uci_datasets/metropt/metropt.csv')
        df = df.drop(['Unnamed: 0', 'timestamp'], axis=1)
        df = df.astype({c: 'float64' for c in df.select_dtypes(include='number').columns})

        # Check for columns with few unique values and drop those columns
        threshold = 10
        few_unique_columns = df.columns[df.nunique() < threshold]
        df = df.drop(columns=few_unique_columns)
        df = df.dropna()
        datasets['metropt'] = df.sample(n=50000, random_state=50000)
    except Exception as e: print(f"Skipping MetroPT-3: {e}")

    return datasets

# ========================================
# 3. HELPER FUNCTIONS
# ========================================
def get_node_types_list(nodes, type_mode, method_category):
    """Returns a list of (node, type_object) for initialization."""
    type_list = []
    np_class = pb.CDPMType() if method_category == 'DPM' else pb.CKDEType()
    gauss_class = pb.LinearGaussianCPDType()
    
    for node in nodes:
        t = gauss_class if type_mode == 'Gaussian' else np_class
        type_list.append((node, t))
    return type_list

# ========================================
# 4. MAIN PIPELINE
# ========================================
if __name__ == '__main__':
    datasets = load_all_datasets()
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=1)
    operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
    
    # Store results dynamically
    results_csv_path = f"{OUTPUT_PATH}/all_pipeline_results.csv"
    experiment_results = []

    print(f"\nLoaded {len(datasets)} dataset(s): {list(datasets.keys())}\n")

    # --- NEW: Tracking flags to skip datasets and folds ---
    target_dataset_reached = False

    for df_name, current_df in datasets.items():
        # Check if we have reached the target starting dataset
        if df_name == 'magic_gamma':
            target_dataset_reached = True
        
        # Skip everything until magic_gamma is found
        if not target_dataset_reached:
            print(f"Skipping dataset '{df_name}' as requested...")
            continue

        n_rows, n_cols = current_df.shape
        mem_mb = current_df.memory_usage(deep=True).sum() / (1024 ** 2)

        print(f"\n{'='*60}")
        print(f"Running Dataset: {df_name}")
        print(f"  Shape        : {n_rows} rows x {n_cols} columns")
        print(f"  Memory usage : {mem_mb:.2f} MB")
        print(f"{'='*60}")

        columns = list(current_df.columns)
        
        fold_idx = 0
        for train_index, test_index in kf.split(current_df):
            X_train, X_test = current_df.iloc[train_index], current_df.iloc[test_index]

            # --- NEW: Skip the first 5 folds if we are on magic_gamma ---
            if df_name == 'magic_gamma' and fold_idx < 5:
                print(f"--- Skipping Fold {fold_idx + 1}/{N_SPLITS} for {df_name} ---")
                fold_idx += 1
                continue

            print(f"\n--- {df_name} | Fold {fold_idx + 1}/{N_SPLITS} | "
                  f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows ---")
            
            for method in METHODS:
                method_cat = 'DPM' if 'SPBN' in method else 'Standard'
                
                for t_mode in TYPE_MODES:
                    init_types = get_node_types_list(columns, t_mode, method_cat)
                    
                    if method_cat == 'DPM':
                        start_network = pb.DPMSemiparametricBN(columns, arcs=[], node_types=init_types)
                        NetworkClass = pb.DPMSemiparametricBN
                    else:
                        start_network = pb.SemiparametricBN(columns, arcs=[], node_types=init_types)
                        NetworkClass = pb.SemiparametricBN

                    comps_to_run = GRID_N_COMPONENTS if method_cat == 'DPM' else [None]

                    for k_cv in GRID_K_FOLD:
                        for patience in GRID_PATIENCE:
                            for n_comp in comps_to_run:
                                run_desc = (f"{df_name} | Fold {fold_idx} | {method} | {t_mode} | "
                                            f"k={k_cv} | patience={patience} | c={n_comp}")
                                print(f"Running: {run_desc}")

                                try:
                                    # Construct scores & arguments
                                    if method_cat == 'Standard':
                                        score_obj = pb.ValidatedLikelihood(X_train, seed=10, k=k_cv)
                                        args_obj = None
                                    else:
                                        dpm_args = {}
                                        cdpm_ref = pb.CDPMType()

                                        for node_name in columns:
                                            dict_key = (node_name, cdpm_ref) 
                                            if method == 'SPBN_CAVI':
                                                dpm_args[dict_key] = pb.Kwargs(inference_method=pb.CAVI(n_components=n_comp))
                                            else:
                                                dpm_args[dict_key] = pb.Kwargs(inference_method=pb.DPCAVI(n_components=n_comp))

                                        args_obj = pb.Arguments(dpm_args) if dpm_args else pb.Arguments()
                                        score_obj = pb.ValidatedLikelihood(X_train, seed=10, k=k_cv, construction_args=args_obj)

                                    current_start = start_network.clone()

                                    # Execution
                                    SPBNetwork = NetworkClass(columns)
                                    hc = pb.GreedyHillClimbing()
                                    t_0 = time.time()

                                    if method == 'hc_ucv':
                                        SPBNetwork = hc.estimate_wbm(operators=operators, score=score_obj,
                                                                     start=current_start, m_bselector=pb.UCV(),
                                                                     epsilon=0.01, patience=patience)
                                        SPBNetwork.fit_wbm(X_train, pb.UCV())
                                    elif method == 'hc_nr':
                                        SPBNetwork = hc.estimate(operators=operators, score=score_obj,
                                                                 start=current_start, epsilon=0.01, patience=patience)
                                        SPBNetwork.fit(X_train)
                                    elif method in ['SPBN_CAVI', 'SPBN_DPCAVI']:
                                        SPBNetwork = hc.estimate(operators=operators, score=score_obj,
                                                                 start=current_start, epsilon=0.01, patience=patience)
                                        SPBNetwork.fit(X_train, args_obj)

                                    t_1 = time.time()
                                    total_time = t_1 - t_0

                                    # Metrics & Saving
                                    slog = float(SPBNetwork.slogl(X_test))

                                    comp_str = f"_c{n_comp}" if n_comp else ""
                                    net_file = (f"{OUTPUT_PATH}/{NetworkClass.__name__}_{method}_{t_mode}"
                                                f"_k{k_cv}_p{patience}{comp_str}_{df_name}_{fold_idx}")
                                    SPBNetwork.save(net_file, include_cpd=True)

                                    # IMPORTANT: Append to CSV directly to preserve past runs if file exists
                                    new_result = pd.DataFrame([{
                                        'dataset': df_name,
                                        'n_rows': n_rows,
                                        'n_cols': n_cols,
                                        'fold': fold_idx,
                                        'initial_network': t_mode,
                                        'learning_method': method,
                                        'k_fold': k_cv,
                                        'patience': patience,
                                        'n_components': n_comp if n_comp else 'N/A',
                                        'log_likelihood': slog,
                                        'time': total_time
                                    }])
                                    
                                    file_exists = os.path.isfile(results_csv_path)
                                    new_result.to_csv(results_csv_path, mode='a', header=not file_exists, index=False)

                                    del SPBNetwork, score_obj, hc, current_start
                                    gc.collect()

                                except Exception as e:
                                    print(f"  [ERROR] Failed on {run_desc}: {e}")
                                    if 'current_start' in locals(): del current_start
                                    gc.collect()

            fold_idx += 1

    print("\n🎉 ALL TARGETED PIPELINE EXPERIMENTS COMPLETED!")