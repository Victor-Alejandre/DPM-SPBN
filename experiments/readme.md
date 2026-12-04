## Experiments
This folder contains the performed experiments for the publication "Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach" [1]. The structure of the experiments is:
- **Synthetic datasets and networks**:
  - **Parameter learning**: These experiments evaluate the density estimation capabilities of the proposed DPM-based CPD modelling for continuous variables. We benchmark our methodology against state-of-the-art continuous Bayesian network models under a fixed-structure paradigm. To ensure a robust evaluation, the models are tested across underlying distributions with varying levels of smoothness. Performance is quantified using the absolute log-likelihood error on a held-out test sample. This experimental framework demonstrates that the superior conditional density estimation achieved by the new DPM-based CPDs directly translates into more accurate joint density estimates.
  - **Structure learning**: The proposed DPM-based CPD modelling is fully integrated into the semiparametric Bayesian network (SPBN) framework. To evaluate its impact on structural discovery, we conducted experiments performing simultaneous structure and parameter learning. Our approach is benchmarked against state-of-the-art SPBNs that utilize kernel density estimators (KDEs) relying on the normal rule (NR) and unbiased cross-validation (UCV) for bandwidth selection.

- **Real datasets**:
  - **First experiment**: We gathered various datasets from the UCI Machine Learning Repository and learned both structure and parameters using the DPM-SPBN and comparing against state-of-the-art SPBN with bandwidth selectors NR and UCV. 


## Experiments
The experiments are organized into three folders: `synthetic_structure_fixed`, `synthetic_structure+parameter`, and `real_data_experiments`. Additionally, complementary files, such as data generation functions and log-density evaluation functions, are included. All experiments use random seeds to ensure reproducibility.

Before running the experiments, we encourage readers to review the available commented code. Output paths must be manually defined by the user to facilitate their own organization of results. Parameters such as the number of folds or the sample size can also be manually adjusted; currently, they are set to the lowest case described in the paper.

Finally, all real datasets have been included in the `real_data_experiments` folder for ease of use. Users must manually initialize the desired dataset by uncommenting it in the respective `.py` file. All datasets have been preprocessed by removing class and discrete features. Below, we list all included datasets.

## Datasets
- Breast Cancer Wisconsin. Wolberg, W. (1990). Breast Cancer Wisconsin (Original) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HP4Z.
- Glass Identification. German, B. (1987). Glass Identification [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5WW2P.
- Qsar Aquatic Toxicitycd c:\Users\G513\PycharmProjects\BandwidthSelection. Ballabio, D., Cassotti, M., Consonni, V., & Todeschini, R. (2014). QSAR aquatic toxicity [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SG7H.
- Qsar Fish Toxicity. Ballabio, D., Cassotti, M., Consonni, V., & Todeschini, R. (2015). QSAR fish toxicity [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JG7B.
- Ionosphere. Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989). Ionosphere [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W01B.
- Yeast. Nakai, K. (1991). Yeast [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5KG68.
- Wine Quality. Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T.
- MAGIC Gamma Telescope. Bock, R. (2004). MAGIC Gamma Telescope [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52C8B.
- Travel Review Ratings. Renjith, S. (2018). Travel Review Ratings [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5C31Q.
- Waveform Database Generator. Breiman, L. & Stone, C. (1984). Waveform Database Generator (Version 1) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CS3C.
- HTRU2. Lyon, R. (2015). HTRU2 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DK6R.
- Physicochemical Properties of Protein Tertiary Structure. Rana, P. (2013). Physicochemical Properties of Protein Tertiary Structure [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5QW3H.

## References
1. Alejandre, V., Larrañaga, & P.Bielza, C. (in submission). Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach. Knowledge Based-Systems.

