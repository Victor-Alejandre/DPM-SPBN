# Dirichlet Process Mixtures Semiparametric Bayesian Networks

This repository contains the implementation of the Dirichlet Process Mixtures Semiparametric Bayesian Networks (DPM-SPBN) model [1], together with the experiments presented in the associated publication, with the aim of ensuring reproducibility[cite: 2].

The proposed approach introduces a new conditional probability distribution (CPD) modelling method based on Dirichlet Process Mixtures (DPM) [2] for the non-parametric component of semiparametric Bayesian networks (SPBNs)[cite: 2]. The experimental results demonstrate improvements in density estimation and structure learning while maintaining competitive computational training times[cite: 2]. In addition, the proposed method improves inference efficiency and reduces the number of components required in the CPD mixtures, resulting in a more compact and interpretable model[cite: 2].

Bayesian networks (BNs) [3], and specifically SPBNs [4], are probabilistic graphical models that efficiently factorize the joint probability distribution of a set of features by leveraging conditional independence between them[cite: 2]. This results in reduced computational effort for joint density estimation[cite: 2]. A BN consists of a graph that encodes these conditional independence relationships, along with a set of conditional distributions associated with each node (feature), conditioned on its parent nodes in the graph[cite: 2].

The DPM model is a fundamental model within Bayesian nonparametrics[cite: 2]. Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required[cite: 2]. In this work, we implement Coordinate Ascent Variational Inference (CAVI) [5] and Memoized Variational Inference [6], the latter extending the former[cite: 2]. These methods are used for inference in DPM-based CPDs for the non-parametric nodes of the proposed SPBNs[cite: 2].

In addition to parameter learning, these inference methods can be incorporated into structure learning procedures, such as Hill Climbing (HC)[cite: 2]. The experimental results show that the proposed inference methods, combined with the new DPM-based CPD modelling, outperform current state-of-the-art BN approaches for modelling continuous variables [4,7,8,9] in terms of density estimation when the network structure is known[cite: 2].

Furthermore, the proposed CPD modelling improves the performance of HC for SPBNs compared with current state-of-the-art approaches using normal rule (NR) and UCV as bandwidth selection methods [4][cite: 2]. The improvements are observed in both Structural Hamming Distance (SHD) and density estimation performance[cite: 2].

Finally, our results demonstrate the advantages of the BN design itself[cite: 2]. In both fixed-structure and structure-learning settings, DPM-SPBN outperforms a pure DPM approach for density estimation, highlighting the benefits of combining DPM-based non-parametric modelling with the structural representation provided by BNs[cite: 2].

## Relationship to Previous Work & Attribution

This project builds upon a multi-generational codebase for SPBNs[cite: 2]. To ensure accurate academic attribution and license compliance, the lineage of the codebase is structured as follows:

* **Original Foundation (PyBNesian):** The core framework originates from the original PyBNesian package, which provides C++ implemented, GPU-accelerated methods for BNs[cite: 2].
* **First Extension (Bandwidth Selection):** This repository directly extends [Bandwidth Selection on Semiparametric Bayesian Networks](https://github.com/Victor-Alejandre/BandwidthSelection), which introduced GPU-accelerated bandwidth selectors (UCV, SCV, and PI) into the parameter and structure learning pipeline[cite: 2].
* **Current Extension (DPM Modelling):** Building on the previous extension, this repository introduces new functionality, inference methods, and experimental components specifically designed for DPM-based modelling in SPBNs[cite: 2].

**Licensing**
A substantial portion of the underlying codebase is derived from PyBNesian and the subsequent Bandwidth Selection repository[cite: 2]. Both prior works are licensed under the MIT License[cite: 2]. In accordance with redistribution terms, the original PyBNesian copyright notice is preserved in `LICENSES/pybnesian-MIT.txt`[cite: 2]. All new modifications, inference methods, and experiments introduced in this repository are copyright © 2026 Victor Alejandre Jimenez and are distributed under the MIT License found in the root directory[cite: 2].

### Key Features
- Integration of DPMs for CPD modelling in the non-parametric components of SPBNs[cite: 2].
- Implementation of CAVI and Memoized Variational Inference for approximate posterior inference, which reduces the required number of CPD mixture components and creates a more interpretable model[cite: 2].
- Integration of these inference methods into structure learning procedures such as HC[cite: 2].
- Underlying implementation in C++ for performance optimization, following the original PyBNesian package, with CPU and GPU (OpenCL) acceleration to maintain competitive training times[cite: 2].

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

The original PyBNesian package [10] introduces a Python library with core methods implemented in C++, leveraging GPU computation via OpenCL[cite: 2]. It provides a complete environment for SPBNs, a type of BN, while also supporting traditional BN models such as discrete and Gaussian networks[cite: 2]. **A GPU is required** for use of this library[cite: 2]. 

Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required[cite: 2]. In this work, we extend PyBNesian by implementing CAVI and Memoized Variational Inference (which extends CAVI) in C++ with GPU acceleration, seamlessly following the package’s existing structure[cite: 2]. These methods serve as the inference process for DPM-based CPDs on the non-parametric nodes[cite: 2]. They can be applied for parameter learning within a fixed network structure, and they are also fully integrated into the HC algorithm for structure learning, performing parameter estimation at each iteration[cite: 2].

## Experiments
The [experiments](experiments/) folder contains the scripts and datasets used in our study[cite: 2]. We evaluated our methods on both synthetic and real-world data to assess their effectiveness[cite: 2]. This folder includes all .py files necessary to reproduce our experiments, with random seeds incorporated to ensure reproducibility[cite: 2]. The real-world datasets are sourced from the UCI Machine Learning Repository, while the synthetic data is generated using functions defined within the code[cite: 2].

### Findings
- **Enhanced Density Estimation:** The proposed inference methods, combined with the new DPM-based CPD modelling, outperform current state-of-the-art BN approaches for modelling continuous variables in terms of density estimation when the network structure is known[cite: 2]. 
- **Improved Structure Learning:** The proposed DPM-based CPD modelling improves the performance of HC for SPBNs compared with current state-of-the-art approaches that use NR and UCV as bandwidth selection methods[cite: 2]. These improvements are directly observed in both SHD and overall density estimation performance[cite: 2].
- **Structural Advantage:** The BN design provides distinct structural benefits[cite: 2]. In both fixed-structure and structure-learning settings, the DPM-SPBN outperforms a pure, standalone DPM approach for density estimation, demonstrating the advantages of combining BN structural representation with DPM-based non-parametric modelling[cite: 2].

## Installation
For installation instructions, see [installation.md](/installation.md)[cite: 2].

## Usage
A detailed guide on how to use the DPM inference methods and network models is available in the [vignette.md](vignette.md)[cite: 2].

## License
This project is licensed under the [LICENSE](LICENSE) file in the repository[cite: 2].

## References
1. Alejandre, V., Bielza, C., & Larrañaga, P. (in submission). Bandwidth selectors on semiparametric Bayesian networks. Information Sciences[cite: 2].
2. C. E. Antoniak, Mixtures of Dirichlet processes with applications to Bayesian nonparametric problems, The annals of statistics (1974) 1152–1174[cite: 2].
3. D. Koller and N. Friedman, Probabilistic Graphical Models: Principles and Techniques, The MIT Press, 2009[cite: 2]. 
4. Atienza, D., Bielza, C., Larrañaga, P., 2022b. Semiparametric Bayesian networks. Information Sciences 584, 564–582[cite: 2].
5. D. M. Blei, M. I. Jordan, Variational inference for Dirichlet process mixtures, Bayesian Analysis 1 (2006) 121 – 143. doi:10.1214/06-BA104[cite: 2].
6. M. C. Hughes, E. Sudderth, Memoized online variational inference for dirichlet process mixture models, Advances in neural information processing systems 26 (2013)[cite: 2].
7. A. Hanea, O. M. Napoles, D. Ababei, Non-parametric bayesian networks: Improving theory and reviewing applications, Reliability Engineering & System Safety 144 (2015) 265–284[cite: 2].
8. G. Elidan, Copula bayesian networks, Advances in neural information processing systems 23 (2010)[cite: 2].
9. S. Boukabour, A. Masmoudi, Semiparametric bayesian networks for continuous data, Communications in Statistics - Theory and Methods 50 (2021) 5974–5996[cite: 2].
10. Atienza, D., Bielza, C., Larrañaga, P., 2022a. PyBNesian: An extensible Python package for Bayesian networks. Neurocomputing 504, 204–209[cite: 2].