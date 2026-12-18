# Dirichlet Process Mixtures Semiparametric Bayesian Networks

This repository contains the implementation of the Dirichlet Process Mixtures Semiparametric Bayesian Networks (DPM-SPBN) model [1], together with the experiments presented in the associated publication, with the aim of ensuring reproducibility.

The proposed approach introduces a new conditional probability distribution (CPD) modelling method based on Dirichlet Process Mixtures (DPM) [2] for the non-parametric component of semiparametric Bayesian networks (SPBNs). The experimental results demonstrate improvements in density estimation and structure learning while maintaining competitive computational training times. In addition, the proposed method improves inference efficiency and reduces the number of components required in the CPD mixtures, resulting in a more compact and interpretable model.

Bayesian networks (BNs) [3], and specifically SPBNs [4], are probabilistic graphical models that efficiently factorize the joint probability distribution of a set of features by leveraging conditional independence between them. This results in reduced computational effort for joint density estimation. A BN consists of a graph that encodes these conditional independence relationships, along with a set of conditional distributions associated with each node (feature), conditioned on its parent nodes in the graph.

The DPM model is a fundamental model within Bayesian nonparametrics. Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required. In this work, we implement Coordinate Ascent Variational Inference (CAVI) [5] and Memoized Variational Inference [6], the latter extending the former. These methods are used for inference in DPM-based CPDs for the non-parametric nodes of the proposed SPBNs. The experimental results show that the proposed inference methods, combined with the new DPM-based CPD modelling, outperform current state-of-the-art BN approaches for modelling continuous variables [4,7,8,9] in terms of density estimation when the network structure is known.

In addition to parameter learning with a fixed structure, these inference methods can be incorporated into structure learning procedures, such as Hill Climbing (HC). The proposed CPD modelling improves the performance of HC for SPBNs compared with current state-of-the-art approaches using normal rule (NR) and unbiased cross-validation (UCV) as bandwidth selection methods [4]. The improvements are observed in both structural Hamming distance (SHD) and density estimation performance.

Finally, our results also demonstrate the advantages of the BN design itself. In both fixed-structure and structure-learning settings, DPM-SPBN outperforms a pure DPM approach for density estimation, highlighting the benefits of combining DPM-based non-parametric modelling with the structural representation provided by BNs.

## Relationship to Previous Work & Attribution

This project builds upon a multi-generational codebase for SPBNs. To ensure accurate academic attribution and license compliance, the lineage of the codebase is structured as follows:

* **Original Foundation (PyBNesian):** The core framework originates from the original PyBNesian package, which provides C++ implemented, GPU-accelerated methods for BNs.
* **First Extension (Bandwidth Selection):** This repository directly extends [Bandwidth Selection on Semiparametric Bayesian Networks](https://github.com/Victor-Alejandre/BandwidthSelection), which introduced GPU-accelerated bandwidth selectors (UCV, SCV, and PI) into the parameter and structure learning pipeline for kernel density estimators of SPBN non-parametric components.
* **Current Extension (DPM Modelling):** Building on the previous extension, this repository introduces new functionality, inference methods, and experimental components specifically designed for DPM-based CPD modelling in SPBNs.

**Licensing**
A substantial portion of the underlying codebase is derived from PyBNesian and the subsequent Bandwidth Selection repository. Both prior works are licensed under the MIT License. In accordance with redistribution terms, the original PyBNesian copyright notice is preserved in `LICENSES/pybnesian-MIT.txt`. All new modifications, inference methods, and experiments introduced in this repository are copyright © 2026 Victor Alejandre Jimenez and are distributed under the MIT License found in the root directory.

### Key Features
- Integration of DPMs for CPD modelling in the non-parametric components of SPBNs.
- Implementation of CAVI and Memoized Variational Inference for approximate posterior inference for CPD learning, which reduces the required number of CPD mixture components and creates a more interpretable model.
- Underlying implementation in C++ for performance optimization, following the original PyBNesian package, with CPU and GPU (OpenCL) acceleration to maintain competitive training times.

## Repository Structure

    /dpm_spbn
    │── /experiments         # Scripts for running experiments on synthetic and real data
    │── /mod_PyBNesian       # Extension of the PyBNesian package with DPM-based modelling, CAVI, and Memoized Variational Inference
    │── /LICENSES            # Contains original licenses, including pybnesian-MIT.txt
    │── vignette.md          # Guide on using the extended package
    │── LICENSE              # License information
    │── README.md            # Main repository documentation
    │── installation.md      # Installation guide
    │── requirements.txt     # List of dependencies
    │── .gitignore           # Ignore unnecessary files

## DPM Inference Extension

The original PyBNesian package provides a GPU-accelerated C++ environment for SPBNs. We extend this framework by implementing 
DPM—a Bayesian nonparametric density estimator—to model the conditional probability distributions (CPDs) of non-parametric nodes [1]. Specifically, the DPM assumes Gaussian mixture components parameterized by a conjugate Normal-Wishart base distribution ($G_0$) over the component means and covariances. To guide these distributions prior to observing data, our implementation allows users to optionally specify the hyperparameters of this base distribution, such as the prior mean, prior covariance matrix, and degrees of freedom (see [1] for the mathematical details of the model).

Because DPM posterior inference lacks a closed-form solution, approximate inference methods are required. We employ Variational Inference (VI) to estimate the posterior distributions of the model parameters and the latent mixture assignments. VI frames the inference task as a deterministic optimization problem, providing a highly effective balance between density estimation accuracy and computational efficiency. We have implemented three deterministic, GPU-accelerated VI methods in C++:

* **CAVI (Coordinate Ascent Variational Inference):** A standard mean-field algorithm that approximates the true posterior by minimizing the Kullback-Leibler (KL) divergence, which is mathematically equivalent to maximizing a lower bound on the marginal likelihood of the data. It uses a fixed concentration parameter to control the dispersion of mixture weights, and the complexity of the model is capped by a predefined maximum truncation level of $K$ components.
* **DPCAVI:** Extends CAVI by placing a Gamma prior on the DP scaling parameter $\alpha$. This fully Bayesian treatment allows the model to automatically infer the optimal rate of component creation directly from the complexity of the data, rather than relying on a fixed concentration assumption.
* **Memoized DPCAVI:** A variant of DPCAVI designed specifically for large-scale datasets. It processes data in continuous batches and introduces a stochastic heuristic for the periodic birth of new components. 

These VI methods serve as the core parameter learning process for DPM-based CPDs. Furthermore, they are fully integrated into SPBNs structure learning algorithms that rely on iterative CPD modelling, such as Hill-Climbing, where parameter estimation is performed natively at each iteration of the structural search.

## Experiments
The [experiments](experiments/) folder contains the scripts and datasets used in our study. We evaluated our methods on both synthetic and real-world data to assess their effectiveness. This folder includes all .py files necessary to reproduce our experiments, with random seeds incorporated to ensure reproducibility. The real-world datasets are sourced from the UCI Machine Learning Repository, while the synthetic data is generated using functions defined within the code.

### Findings
- **Enhanced Density Estimation:** The proposed inference methods, combined with the new DPM-based CPD modelling, outperform current state-of-the-art BN approaches for modelling continuous variables in terms of density estimation when the network structure is known. 
- **Improved Structure Learning:** The proposed DPM-based CPD modelling improves the performance of HC for SPBNs compared with current state-of-the-art approaches that use kernel density estimators with NR and UCV as bandwidth selection methods. These improvements are directly observed in both SHD and overall density estimation performance.
- **Structural Advantage:** The BN design provides distinct structural benefits. In both fixed-structure and structure-learning settings, the DPM-SPBN outperforms a pure, standalone DPM approach for density estimation, demonstrating the advantages of combining BN structural representation with DPM-based non-parametric modelling.

## Installation
For installation instructions, see [installation.md](/installation.md).

## Usage
A detailed guide on how to use the DPM inference methods and network models is available in the [vignette.md](vignette.md).

## License
This project is licensed under the [LICENSE](LICENSE) file in the repository.

## References
1. Alejandre, V., Larrañaga, & P.Bielza, C. (in submission). Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach. Knowledge Based-Systems.
2. C. E. Antoniak, Mixtures of Dirichlet processes with applications to Bayesian nonparametric problems, The annals of statistics (1974) 1152–1174.
3. D. Koller and N. Friedman, Probabilistic Graphical Models: Principles and Techniques, The MIT Press, 2009. 
4. Atienza, D., Bielza, C., Larrañaga, P., 2022b. Semiparametric Bayesian networks. Information Sciences 584, 564–582.
5. D. M. Blei, M. I. Jordan, Variational inference for Dirichlet process mixtures, Bayesian Analysis 1 (2006) 121 – 143. doi:10.1214/06-BA104.
6. M. C. Hughes, E. Sudderth, Memoized online variational inference for dirichlet process mixture models, Advances in neural information processing systems 26 (2013).
7. A. Hanea, O. M. Napoles, D. Ababei, Non-parametric bayesian networks: Improving theory and reviewing applications, Reliability Engineering & System Safety 144 (2015) 265–284.
8. G. Elidan, Copula bayesian networks, Advances in neural information processing systems 23 (2010).
9. S. Boukabour, A. Masmoudi, Semiparametric bayesian networks for continuous data, Communications in Statistics - Theory and Methods 50 (2021) 5974–5996.
10. Atienza, D., Bielza, C., Larrañaga, P., 2022a. PyBNesian: An extensible Python package for Bayesian networks. Neurocomputing 504, 204–209.
