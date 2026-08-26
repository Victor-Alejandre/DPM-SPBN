# Dirichlet Process Mixtures Semiparametric Bayesian Networks

This repository contains the implementation of the Dirichlet Process Mixtures Semiparametric Bayesian Networks (DPM-SPBN) model [1], together with the experiments presented in the associated publication, with the aim of ensuring reproducibility.

The proposed approach introduces a new conditional probability distribution (CPD) modelling method based on Dirichlet Process Mixtures (DPM) [2] for the non-parametric component of semiparametric Bayesian networks. The experimental results demonstrate improvements in density estimation and structure learning while maintaining competitive computational training times. In addition, the proposed method improves inference efficiency and reduces the number of components required in the CPD mixtures, resulting in a more compact and interpretable model.

Bayesian networks [3], and specifically semiparametric Bayesian networks [4], are probabilistic graphical models that efficiently factorize the joint probability distribution of a set of features by leveraging conditional independence between them. This results in reduced computational effort for joint density estimation.  Bayesian network consists of a graph that encodes these conditional independence relationships, along with a set of conditional distributions associated with each node (feature), conditioned on its parent nodes in the graph.

The DPM model is a fundamental model within Bayesian nonparametrics. Because posterior inference in DPMs generally does not admit a closed-form solution, approximate inference methods are required. In this work, we implement Coordinate Ascent Variational Inference (CAVI) [5] and Memoized Variational Inference [6], the latter extending the former. These methods are used for inference in DPM-based conditional probability distributions (CPDs) for the non-parametric nodes of the proposed SPBNs.

In addition to parameter learning, these inference methods can be incorporated into structure learning procedures, such as Hill Climbing (HC). The experimental results show that the proposed inference methods, combined with the new DPM-based CPD modelling, outperform current state-of-the-art Bayesian network approaches for modelling continuous variables [4,7,8,9] in terms of density estimation when the network structure is known.

Furthermore, the proposed CPD modelling improves the performance of HC for semiparametric Bayesian networks compared with current state-of-the-art approaches using NR and UCV as bandwidth selection methods [4]. The improvements are observed in both Structural Hamming Distance (SHD) and density estimation performance.

Finally, our results demonstrate the advantages of the Bayesian network design itself. In both fixed-structure and structure-learning settings, DPM-SPBN outperforms a pure DPM approach for density estimation, highlighting the benefits of combining DPM-based non-parametric modelling with the structural representation provided by Bayesian networks.


## Relationship to Previous Work

This repository extends the implementation presented in
[Bandwidth Selection on Semiparametric Bayesian Networks](https://github.com/Victor-Alejandre/BandwidthSelection).

Parts of the codebase have been reused and further developed from the
original repository. This project introduces new functionality, inference
methods, and experimental components for Dirichlet Process Mixture-based
modelling in semiparametric Bayesian networks.

The original repository is licensed under the MIT License. The reused and
modified code in this repository is distributed in accordance with the terms
of the MIT License.



### Key Features
- Integration of Dirichlet Process Mixtures for CPD modelling into semiparametric Bayesian network learning frameworks for both parameters and structure.
- Underlying implementation in C++ for performance optimization following the original PyBNesian package.
- CPU and GPU design for the different tasks acceleration to handle large-scale datasets with OpenCL.


## Repository Structure

```
/bandwidth_selection
│── /experiments         # Scripts for running experiments on synthetic and real data
│── /mod_PyBNesian          # Extension of the PyBNesian package with bandwidth selectors UCV, SCV and PI for structure and parameter learning of SPBNs
│── vignette.md            # Guide on using the extended package
│── LICENSE              # License information
│── README.md            # Main repository documentation
│── installation.md           # Installation guide
│── requirements.txt     # List of dependencies
│── .gitignore           # Ignore unnecessary files
```

## Bandwidth Selectors Extension

The original PyBNesian package [10] introduces a Python library with core methods implemented in C++, leveraging GPU computation via OpenCL. It provides a complete environment for SPBNs, a type of Bayesian Network, while also supporting traditional BN models such as discrete and Gaussian networks. SPBNs integrate both parametric and non-parametric approaches for density estimation. Since BNs involve both parameter and structure learning, PyBNesian offers support for both. In the non-parametric approach, the bandwidth parameter for conditional kernel density estimators (CKDEs) is selected using the normal rule. For structure learning, both the PC and Hill-Climbing (HC) algorithms are available. **A GPU is required** for use of this library.

In this work, we extend PyBNesian while preserving its original functionality. The bandwidth selectors UCV, SCV, and PI have been implemented in C++ with GPU acceleration, following the package’s existing structure. These bandwidth selectors serve as parameter learning methods in the non-parametric approach, as they determine the bandwidth of CKDEs used in non-parametric nodes. They can be applied within a fixed structure and are also integrated into the HC algorithm for structure learning, where parameter estimation is performed at each iteration.


## Experiments
The [experiments](experiments/) folder contains the scripts and datasets used in our study. We evaluated our methods on both synthetic and real-world data to assess their effectiveness. This folder includes all .py files necessary to reproduce our experiments, with random seeds incorporated to ensure reproducibility. The real-world datasets are sourced from the UCI Machine Learning Repository, while the synthetic data is generated using functions defined within the code.

### Findings
- Enhanced Density Estimation: The bandwidth selectors improve the learning of SPBNs in the parameter learning paradigm by enabling more accurate density estimations through CKDEs for the nodes, resulting in better joint density estimates, as demonstrated in the synthetic data experiments. This experiments also show that the current normal rule presents as a robust alternative to the proposed bandwidth selectors in the learning structure paradigm.
- Improvement in Real-World Scenarios: The introduced bandwidth selectors (UCV, SCV, and PI) prove highly effective in real-world scenarios, leading to better log-likelihood values and significant improvements in density estimation. UCV stands out, particularly in high sample size scenarios, where it provides superior performance. 
-  Overall Impact: The integration of bandwidth selectors in non-parametric models like SPBNs ensures enhanced performance in both parameter and structure learning, with improved density estimations contributing to more accurate and reliable models.

## Installation

For installation instructions, see [installation.md](/installation.md).

## Usage

A detailed guide on how to use the bandwidth selectors is available in the [vignette.md](vignette.md).



## License

This project is licensed under the [LICENSE](LICENSE) file in the repository.


## References
1. Alejandre, V., Bielza, C., & Larrañaga, P. (in submission). Bandwidth selectors on semiparametric Bayesian networks. Information Sciences.
2. C. E. Antoniak, Mixtures of Dirichlet processes with applications to Bayesian nonparametric problems, The annals of statistics (1974) 1152–1174.
3. D. Koller and N. Friedman, Probabilistic Graphical Models: Principles and Techniques, The MIT Press, 2009. 
4. Atienza, D., Bielza, C., Larrañaga, P., 2022b. Semiparametric Bayesian networks. Information Sciences 584, 564–582.
5. D. M. Blei, M. I. Jordan, Variational inference for Dirichlet process mixtures, Bayesian Analysis 1 (2006) 121 – 143. doi:10.1214/06-BA104.
6. M. C. Hughes, E. Sudderth, Memoized online variational inference for dirichlet process mixture models, Advances in neural information processing systems 26 (2013).
7. A. Hanea, O. M. Napoles, D. Ababei, Non-parametric bayesian networks: Improving theory and reviewing applications, Reliability Engineering & System Safety 144 (2015) 265–284.
8. G. Elidan, Copula bayesian networks, Advances in neural information processing systems 23 (2010).
9. S. Boukabour, A. Masmoudi, Semiparametric bayesian networks for continuous data, Communications in Statistics - Theory and Methods 50 (2021) 5974–5996
10. Atienza, D., Bielza, C., Larrañaga, P., 2022a. PyBNesian: An extensible Python package for Bayesian networks. Neurocomputing 504, 204–209.
