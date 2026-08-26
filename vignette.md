# Vignette: Bandwidth Selection for Semi-Parametric Bayesian Networks (SPBNs)

## 1. Introduction  
This vignette provides an overview of how to use the **UCV, SCV, and PI** bandwidth selectors for density estimation in **Semiparametric Bayesian Networks (SPBNs)**. These selectors enhance both **parameter and structure learning**, leading to improved density estimation.

## 2. Installation  
We recommend using a virtual environment for running and utilizing this extension of PyBNesian. For installation instructions, please refer to the [Installation Guide](installation.md). Additionally, ensure all dependencies are installed:

```sh

pip install -r requirements.txt

```

Alternatively, install the key libraries manually:

```sh

pip install pytest==8.1.1 pandas==2.2.1 numpy==1.26.4 pyarrow==8.0.0 pybind11==2.12.0 scipy==1.13.0

```

A GPU with OpenCL support is a must for efficient computation.

## 3. Loading Data and packages

### 3.1 Import Required Modules

```python

import numpy as np
import pandas as pd
import pybnesian as pb

```

## 3.2 Load a Dataset or simulate data

```python

data = pd.read_csv("datasets/sample_data.csv")
data = np.random.multivariate_normal([0,0,0,0],  np.array([
    [0.97782604, 0.85806336, 0.29980987, 0.62695158],
    [0.85806336, 0.82266624, 0.56313379, 0.46983408],
    [0.29980987, 0.56313379, 0.74767704, 0.40006906],
    [0.62695158, 0.46983408, 0.40006906, 0.8120871 ]
]), 100)
```


## 4. Training an SPBN given the structure

### 4.1 Define a network structure
For defining the SPBN and its structure, we use the functions provided by the PyBNesian package. Specifically, we initialize the SPBN by specifying the nodes, arcs, and node types. Here’s how you can define it:

```python
SPBN = pb.SemiparametricBN(['A', 'B', 'C', 'D'],
                                           arcs = [('A', 'C'), ('B', 'C'), ('C','D')],
                                           node_types = [('A', pb.LinearGaussianCPDType()), ('B', pb.CKDEType()), ('C', pb.CKDEType()), ('D', pb.LinearGaussianCPDType())])
```

For more information on available methods and functionalities, please refer to the official PyBNesian [API documentation](https://pybnesian.readthedocs.io/en/latest/api/factors.html)
### 4.2 Learn the parameters given the structure with the different bandwidth selectors
```python
#Usage of current Normal rule for learning parameters
SPBN.fit(data)

#Usage of the proposed bandwidth selectors:
#First we initialize them
UCV = pb.UCV()
#SCV = pb.SCV()
#PI = pb.PI()

#Then we use .fit_wbm(data, bandwidth_selector) method for the SPBN
SPBN.fit_wbm(sample, UCV)
#SPBN.fit_wbm(sample, SCV)
#SPBN.fit_wbm(sample, PI)

```

## 5. Running Structure Learning with Hill-Climbing (HC)
### Define the network
We define an SPBN for the starting point of the HC algorithm. In this case the initialization is only done with the nodes and node types.
```python

SPBN = pb.SemiparametricBN(['A', 'B', 'C', 'D'],
                            node_types = [('A', pb.LinearGaussianCPDType()), ('B', pb.LinearGaussianCPDType()), ('C', pb.LinearGaussianCPDType()), ('D', pb.LinearGaussianCPDType()), ('E', pb.LinearGaussianCPDType())])

```
### Learning of the structure and parameters
Following we present the current approach of learning the structure in SPBNs with the normal rule. We will use the ValidatedLikelihood with a seed for reproducibility and a 5-fold cross-validation scheme and a tolerance epsilon of 0.01. 
```python
#We first define a SPBN which is goint to be the final learnt network
SPBN_final = pb.SemiparametricBN(['A', 'B', 'C', 'D'])
#We define the learning algorithm and the operators for the HC search
x = pb.GreedyHillClimbing()
operators=pb.OperatorPool([pb.ArcOperatorSet(),pb.ChangeNodeTypeSet()])
#Finally estimate the structure given the data
SPBN_final = x.estimate(operators=operators, score=pb.ValidatedLikelihood(data, seed=10, k=5),
                                   start=SPBN, epsilon=0.01)
#We learn the parameters as in Section 4.
SPBN_final.fit(data)
```
Now for using the implemented bandwidth selectors we initialize them and use the .estimate_wbm() for the HC that directly uses the given bandwidth selector. The learning scheme is the same.

```python
#We first define a SPBN which is goint to be the final learnt network
SPBN_final = pb.SemiparametricBN(['A', 'B', 'C', 'D')
#We define the learning algorithm and the operators for the HC search
x = pb.GreedyHillClimbing()
operators=pb.OperatorPool([pb.ArcOperatorSet(),pb.ChangeNodeTypeSet()])
bandwidth_selector = pb.UCV()
#bandwidth_selector = pb.SCV()
#bandwidth_selector = pb.PI()
#Finally estimate the structure given the data
SPBN_final = x.estimate_wbm(operators=operators, score=pb.ValidatedLikelihood(sample, seed=10, k=5),
                                        start=SPBN, m_bselector=bandwidth_selector, epsilon=0.01)
#We learn the parameters as in Section 4.
SPBN_final.fit_wbm(sample, bandwidht_selector)
```
Finally, we may combine NR and UCV for computational efficiency upon the resutls shown in [1]:
```python
#We first define a SPBN which is goint to be the final learnt network
SPBN_final = pb.SemiparametricBN(['A', 'B', 'C', 'D')
#We define the learning algorithm and the operators for the HC search
x = pb.GreedyHillClimbing()
operators=pb.OperatorPool([pb.ArcOperatorSet(),pb.ChangeNodeTypeSet()])
bandwidth_selector = pb.UCV()
#Finally estimate the structure given the data using NR
SPBN_final = x.estimate(operators=operators, score=pb.ValidatedLikelihood(sample, seed=10, k=5),
                                        start=SPBN, epsilon=0.01)
#We learn the parameters as in Section 4.
SPBN_final.fit_wbm(sample, bandwidht_selector)
```

## Other implementations
The proposed bandwidth selectors are also available for parameter learning in Kernel Density Estimators (KDEs), which are already implemented in the PyBNesian package. With this extension, KDEs can now leverage GPU acceleration for bandwidth selection, improving efficiency and scalability.
```Python
#Define the KDE with the bandwidth selector and variables
bandwidth_selector = pb.SCV()
KDE = pb.KDE(['A', 'B', 'C', 'D'], bandwidth_selector)
#Learn the bandwidth
KDE.fit(data)

```

## 8. References  
1. Alejandre, V., Bielza, C., & Larrañaga, P. (in submission). Bandwidth selectors on semiparametric Bayesian networks. Information Sciences.


