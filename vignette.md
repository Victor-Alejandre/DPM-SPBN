# Vignette: Dirichlet Process Mixtures for Semiparametric Bayesian Networks (DPM-SPBNs)

## 1. Introduction
This vignette provides a guide on how to use Dirichlet Process Mixtures (DPMs) for density estimation in the non-parametric components of Semiparametric Bayesian Networks (SPBNs). This new approach substitutes standard Kernel Density Estimators (KDEs) with DPMs to reduce the required number of components and improve inference efficiency. 

Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required[cite: 6]. This package implements three deterministic Variational Inference approaches to solve this:
* **CAVI (Coordinate Ascent Variational Inference):** A standard mean-field variational algorithm that converts the inference problem into an optimization problem, bounding the marginal probabilities[cite: 6]. 
* **DPCAVI:** An extension of CAVI that places a Dirichlet Process (DP) prior on the scaling parameter α, allowing the model to automatically learn the parameter that controls the creation of new mixture components[cite: 6].
* **MemoizedDPCAVI:** A batch-processing variation of DPCAVI designed for large-scale datasets, converging faster by utilizing an automatic heuristic to establish the maximum number of components.

## 2. Setup and Data Loading
Ensure that PyBNesian and its dependencies are installed in your environment. A GPU with OpenCL support is highly recommended for efficient computation[cite: 3].

### 2.1 Import Required Modules
    import numpy as np
    import pandas as pd
    import pybnesian as pb

### 2.2 Load or Simulate Data
    # Simulate continuous multivariate data
    data = pd.DataFrame(
        np.random.multivariate_normal([0, 0, 0, 0], np.array([
            [0.97, 0.85, 0.29, 0.62],
            [0.85, 0.82, 0.56, 0.46],
            [0.29, 0.56, 0.74, 0.40],
            [0.62, 0.46, 0.40, 0.81]
        ]), 1000),
        columns=['A', 'B', 'C', 'D']
    )

## 3. Initializing the Three Inference Methods
Before learning parameters or structure, you must choose and configure one of the three available variational inference methods for the DPMs[cite: 4, 5]. 

    # Method 1: Standard CAVI
    # Requires defining a fixed maximum number of components.
    cavi_method = pb.CAVI(n_components=20)
    
    # Method 2: DPCAVI (CAVI with a DP prior on alpha)
    # Allows the model to better adapt the effective number of components.
    dpcavi_method = pb.DPCAVI(n_components=20)
    
    # Method 3: Memoized DPCAVI
    # Batch variation optimized for large datasets with heuristic component allocation.
    memoized_method = pb.MemoizedDPCAVI(
        batch_size=1000, 
        birth_freq=5, 
        birth_max_iter=15, 
        max_iter=100
    )

## 4. Training a DPM-SPBN (Parameter Learning)
To define a DPM-SPBN, we use the `pb.DPMSemiparametricBN` class and specify our non-parametric nodes using `pb.CDPMType()` instead of standard KDEs[cite: 4, 5].

    # 1. Define nodes, arcs, and node types
    nodes = ['A', 'B', 'C', 'D']
    arcs = [('A', 'C'), ('B', 'C'), ('C', 'D')]
    node_types = [
        ('A', pb.LinearGaussianCPDType()), 
        ('B', pb.CDPMType()), 
        ('C', pb.CDPMType()), 
        ('D', pb.LinearGaussianCPDType())
    ]
    
    # 2. Initialize the DPM-SPBN
    dpm_spbn = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=node_types)
    
    # 3. Map your chosen inference method (e.g., dpcavi_method) to the CDPM nodes
    dpm_args = {}
    cdpm_ref = pb.CDPMType()
    for node_name in ['B', 'C']:
        dpm_args[(node_name, cdpm_ref)] = pb.Kwargs(inference_method=dpcavi_method)
    
    arguments = pb.Arguments(dpm_args)
    
    # 4. Fit the parameters
    dpm_spbn.fit(data, arguments)

## 5. Running Structure Learning with Hill-Climbing (HC)
The proposed inference methods can also be integrated directly into structure learning procedures like Hill Climbing. The parameter estimation is performed at each iteration of the structural search using your configured method[cite: 4].

    # 1. Define an initial empty graph
    start_graph = pb.DPMSemiparametricBN(nodes, arcs=[], node_types=node_types)
    
    # 2. Set up the scoring metric (passing the DPM arguments to the constructor)
    score = pb.ValidatedLikelihood(data, seed=10, k=5, construction_args=arguments)
    
    # 3. Configure the Hill-Climbing search
    hc = pb.GreedyHillClimbing()
    operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])
    
    # 4. Estimate the structure
    final_dpm_spbn = hc.estimate(
        operators=operators, 
        score=score, 
        start=start_graph, 
        epsilon=0.01, 
        patience=5
    )
    
    # 5. Fit the final model's parameters
    final_dpm_spbn.fit(data, arguments)

## 6. Standalone DPM Inference
If you wish to use the Dirichlet Process Mixture model outside of the Bayesian Network structural context for standard density estimation, the package provides a standalone `DPM` implementation[cite: 4, 5].

    # Initialize a standalone DPM for specific variables using any of the three methods
    # Here we use the Memoized DPCAVI method defined in Section 3
    standalone_dpm = pb.DPM(['A', 'B'], memoized_method)
    
    # Fit the model
    standalone_dpm.fit(data)
    
    # Calculate log-likelihood
    log_likelihood = standalone_dpm.slogl(data)

## References
1. Alejandre, V., Bielza, C., & Larrañaga, P. (in submission). Bandwidth selectors on semiparametric Bayesian networks. Information Sciences.
2. Blei, D. M., & Jordan, M. I. (2006). Variational inference for Dirichlet process mixtures. *Bayesian Analysis*, 1(1), 121-144[cite: 6].