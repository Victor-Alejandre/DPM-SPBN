# Vignette: Dirichlet Process Mixtures for Semiparametric Bayesian Networks (DPM-SPBNs)

## 1. Introduction
This vignette provides a guide on how to use Dirichlet Process Mixtures (DPMs) for density estimation in the non-parametric components of Semiparametric Bayesian Networks (SPBNs) [1]. This new approach substitutes standard Kernel Density Estimators (KDEs) with DPMs to reduce the required number of components and improve inference efficiency. 

Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required. This package implements three deterministic Variational Inference approaches to solve this:
* **CAVI (Coordinate Ascent Variational Inference) [2]:** A standard mean-field variational algorithm that converts the inference problem into an optimization problem. Drawback of this approximation method is the need to set a maximum fixed number of components K.
* **GPCAVI:** An extension of CAVI that places a Gamma prior on the Dirichlet Process (DP) scaling parameter α, allowing the model to automatically learn the parameter that controls the creation of new mixture components.
* **MemoizedGPCAVI [3]:** A batch-processing variation of GPCAVI designed for large-scale datasets, converging faster by utilizing an automatic heuristic to establish the maximum number of components.

## 2. Installation
We recommend using a virtual environment for running and utilizing this extension of PyBNesian. For installation instructions, please refer to the Installation Guide. Additionally, ensure all dependencies are installed:

    pip install -r requirements.txt

Alternatively, install the key libraries manually:

    pip install pytest==8.1.1 pandas==2.2.1 numpy==1.26.4 pyarrow==8.0.0 pybind11==2.12.0 scipy==1.13.0

A GPU with OpenCL support is a must for efficient computation.

## 3. Setup and Data Loading
Before building the models, we must import the necessary libraries and prepare our dataset. PyBNesian expects data in a `pandas.DataFrame`.

### 3.1 Import Required Modules

    import numpy as np
    import pandas as pd
    import pybnesian as pb

### 3.2 Load or Simulate Data
Here we simulate a continuous multivariate dataset to demonstrate the density estimation capabilities.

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

## 4. Variational Inference Methods & Parameters
To use the DPMs, you must initialize one of the three inference methods. Below is a detailed breakdown of the parameters available to configure these methods.

### Shared Base Parameters
All three methods (`CAVI`, `GPCAVI`, `MemoizedGPCAVI`) share the following core parameters:
* `n_components` (int, default=10): The maximum number of mixture components to consider.
* `tol` (float, default=0.001/1e-4): The convergence threshold. Inference stops when the lower bound average gain is below this threshold.
* `reg_covar` (float, default=1e-6): Non-negative regularization added to the diagonal of covariance matrices to ensure they remain positive definite.
* `max_iter` (int, default=100/1000): The maximum number of iterations to perform.
* `n_init` (int, default=1): The number of initializations to perform. The best results are kept.
* `random_state` (int, default=0): Seed for reproducible initializations.
* **Gaussian Base Distribution Parameters ($G_0$):** 
  In a Gaussian DPM, the base distribution $G_0$ generates the parameters for each mixture component. To ensure tractable variational updates, this is typically modeled using a conjugate Normal-Wishart (or Normal-Inverse-Wishart) prior over the component means and covariances. You can optionally guide this prior using:
  * `mean_prior` ($\boldsymbol{\mu}_0$): The prior expected value for the mean of each Gaussian component.
  * `mean_precision_prior` ($\kappa_0$): A scalar that controls the strength of the belief in the `mean_prior`. Higher values strictly constrain the component means to be located near the `mean_prior`, while lower values allow them to be driven entirely by the data.
  * `covariance_prior` ($\mathbf{W}_0$): The prior scale matrix for the component covariances. It sets the expected shape and volume of the clusters before observing any data.
  * `degrees_of_freedom_prior` ($\nu_0$): The degrees of freedom for the Wishart distribution. It dictates the confidence in the `covariance_prior`. (Note: This must be at least equal to the dimensionality of your data).

### Method-Specific Parameters
* **CAVI:** 
  * `weight_concentration_prior`: Acts as the fixed scaling parameter $\alpha$ of the Dirichlet Process. In the stick-breaking construction, $\alpha$ controls the dispersion of the weights. A higher $\alpha$ encourages the model to break smaller "sticks," resulting in more active mixture components. A lower $\alpha$ concentrates the probability mass on fewer components.
* **GPCAVI:** 
  * `s1_prior` (shape) and `s2_prior` (inverse scale/rate): Instead of assuming a fixed $\alpha$, GPCAVI places a Gamma prior on the scaling parameter itself, such that $\alpha \sim \text{Gamma}(s_1, s_2)$. This fully Bayesian treatment allows the model to automatically infer the optimal rate of component creation directly from the complexity of the data.
* **MemoizedGPCAVI:** Adds batch-processing and heuristic component creation parameters:
  * `batch_size` (int, default=0): The number of samples to process in a single batch.
  * `birth_freq` (int, default=1): How often (in iterations) the algorithm attempts to create new components.
  * `birth_max_iter` (int, default=15): The maximum number of iterations allowed for the birth phase to converge.

### 4.1 Initializing the Inference Methods (Code Examples)

    # 1. Standard CAVI
    cavi_method = pb.CAVI(n_components=20, max_iter=1000, tol=0.001)

    # 2. GPCAVI (CAVI with a DP prior on alpha)
    gpcavi_method = pb.GPCAVI(n_components=20, max_iter=100)

    # 3. Memoized GPCAVI
    memoized_method = pb.MemoizedGPCAVI(
        n_components=20,
        batch_size=1000, 
        birth_freq=5, 
        birth_max_iter=15, 
        max_iter=100
    )

## 5. Training a DPM-SPBN (Parameter Learning)
To learn the parameters of a network with a known structure, we define a `DPMSemiparametricBN`. Instead of assigning `pb.CKDEType()` to non-parametric nodes, we assign `pb.CDPMType()`.

    # 1. Define nodes, arcs, and node types
    nodes = ['A', 'B', 'C', 'D']
    arcs = [('A', 'C'), ('B', 'C'), ('C', 'D')]
    node_types = [
        ('A', pb.LinearGaussianCPDType()), 
        ('B', pb.CDPMType()), # Non-parametric node using DPM
        ('C', pb.CDPMType()), # Non-parametric node using DPM
        ('D', pb.LinearGaussianCPDType())
    ]

    # 2. Initialize the DPM-SPBN
    dpm_spbn = pb.DPMSemiparametricBN(nodes, arcs=arcs, node_types=node_types)

    # 3. Map your chosen inference method (e.g., gpcavi_method) to the CDPM nodes
    dpm_args = {}
    cdpm_ref = pb.CDPMType()
    for node_name in ['B', 'C']:
        dpm_args[(node_name, cdpm_ref)] = pb.Kwargs(inference_method=gpcavi_method)

    # 4. Wrap arguments and fit the network parameters to the data
    arguments = pb.Arguments(dpm_args)
    dpm_spbn.fit(data, arguments)

## 6. Running Structure Learning with Hill-Climbing (HC)
The proposed variational inference methods can be integrated directly into structure learning procedures like Hill Climbing. The DPM parameter estimation is performed at each iteration of the search.

    # 1. Define an initial empty graph containing only the nodes and their types
    start_graph = pb.DPMSemiparametricBN(nodes, arcs=[], node_types=node_types)

    # 2. Set up the scoring metric
    # Note: We pass the 'arguments' object so the scoring function knows which inference method to use
    score = pb.ValidatedLikelihood(data, seed=10, k=5, construction_args=arguments)

    # 3. Configure the Hill-Climbing search and valid structural operators
    hc = pb.GreedyHillClimbing()
    operators = pb.OperatorPool([pb.ArcOperatorSet(), pb.ChangeNodeTypeSet()])

    # 4. Estimate the optimal structure
    final_dpm_spbn = hc.estimate(
        operators=operators, 
        score=score, 
        start=start_graph, 
        epsilon=0.01, 
        patience=5
    )

    # 5. Fit the final model's parameters using the discovered structure
    final_dpm_spbn.fit(data, arguments)

## 7. Standalone DPM Inference
If you wish to use the Dirichlet Process Mixture model outside of the Bayesian Network structural context for standard density estimation, the package provides a standalone `DPM` implementation[cite: 4, 5, 7].

    # Initialize a standalone DPM for specific variables
    # Here we apply the Memoized GPCAVI method defined in Section 4.1
    standalone_dpm = pb.DPM(['A', 'B'], memoized_method)

    # Fit the DPM model to the data
    standalone_dpm.fit(data)

    # Extract learned parameters
    weights = standalone_dpm.mixture_weights()
    components = standalone_dpm.num_components()

    # Calculate the sum of the log-likelihoods for the dataset
    log_likelihood = standalone_dpm.slogl(data)

## References
1. Alejandre, V., Larrañaga, & P.Bielza, C. (in submission). Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach. Knowledge Based-Systems.
2. Blei, D. M., & Jordan, M. I. (2006). Variational inference for Dirichlet process mixtures. *Bayesian Analysis*, 1(1), 121-144.
3. M. C. Hughes, E. Sudderth, Memoized online variational inference for dirichlet process mixture models, Advances in neural information processing systems 26 (2013).
