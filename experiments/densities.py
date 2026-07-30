"""
Density Functions for Bayesian Network Experiments
==================================================

This module defines the underlying probability distributions (densities) used to generate 
and evaluate data for Bayesian network experiments. It serves as a reusable 
library defining the ground-truth data-generating processes.

Supported Network Sizes:
------------------------
* 5-Node Networks
* 10-Node Networks
* 15-Node Networks

Density Configurations:
-----------------------
For each network size, four levels of complexity are defined:
1. Smooth: Models mild, continuous transitions using a mix of Gaussian and simple non-parametric distributions.
2. Medium: Introduces moderate complexities, varying weights, and slightly irregular mixtures.
3. Rough: Designed to represent challenging, irregular underlying distributions with sharp transitions and complex mixtures.
4. Fully Non-Parametric: All nodes (marginal and conditional) are entirely non-Gaussian, utilizing complex mixtures and transformations.

Core Functionality:
-------------------
Each configuration provides two mathematically consistent functions:
* `sampling_*`: Generates synthetic observations by drawing from marginal distributions for root nodes and conditional distributions for child nodes.
* `log_density_*`: Evaluates the true joint probability density of a given dataset, utilizing multithreading across individual node density calculations to ensure rapid evaluation.
"""

import math
import pandas as pd
import numpy as np
import scipy.stats
from concurrent.futures import ThreadPoolExecutor
import warnings

# Suppress deprecation warnings for cleaner experimental outputs
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)


# ==============================================================================
# 5-NODE NETWORKS
# ==============================================================================
"""
5-Node Network Structure:
- Node A (Index 0): Marginal
- Node B (Index 1): Marginal
- Node C (Index 2): Conditional on A, B
- Node D (Index 3): Conditional on C
- Node E (Index 4): Conditional on D
"""

# ------------------------------------------------------------------------------
# 5-Node: Smooth Configuration
# ------------------------------------------------------------------------------

def sampling_five_smooth(seed, N=100):
    """
    Samples from the 5-node smooth density configuration.
    Nodes A and B are independent marginals (Gaussian and Gaussian mixture, respectively).
    Nodes C, D, and E are conditional combinations with additive Gaussian noise.
    """
    np.random.seed(seed)
    u = np.random.uniform(size=N)
    sample = np.zeros((N, 5))
    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1) # A (Marginal Gaussian)
        if u[i] <= 0.5:
            sample[i, 1] = np.random.normal(-2, 2) # B (Marginal Mixture)
        else:
            sample[i, 1] = np.random.normal(2, 2)
            
        sample[i, 2] = sample[i, 0]*sample[i, 1] + np.random.normal(0, 1) # C | A, B
        sample[i, 3] = np.random.normal(10 + 0.8*sample[i, 2], 0.5) # D | C
        sample[i, 4] = 1/(1 + math.exp(-1 * sample[i, 3])) + np.random.normal(0, 0.5) # E | D
    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_smooth(x):
    """Evaluates marginal density for Node A."""
    return scipy.stats.norm().pdf(x.iloc[0])

def compute_density_part2_five_smooth(x):
    """Evaluates marginal density for Node B[cite: 9]."""
    return 0.5 * scipy.stats.norm(-2, 2).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(2, 2).pdf(x.iloc[1])

def compute_density_part3_five_smooth(x):
    """Evaluates conditional density for Node C | A, B[cite: 9]."""
    return scipy.stats.norm(x.iloc[0] * x.iloc[1], 1).pdf(x.iloc[2])

def compute_density_part4_five_smooth(x):
    """Evaluates conditional density for Node D | C[cite: 9]."""
    return scipy.stats.norm(10 + 0.8 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_smooth(x):
    """Evaluates conditional density for Node E | D[cite: 9]."""
    return scipy.stats.norm(1 / (1 + math.exp(-1 * x.iloc[3])), 0.5).pdf(x.iloc[4])

def log_density_five_smooth(x):
    """Aggregates partial densities to compute the true joint log-density for 5-node smooth configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_smooth, x),
            executor.submit(compute_density_part2_five_smooth, x),
            executor.submit(compute_density_part3_five_smooth, x),
            executor.submit(compute_density_part4_five_smooth, x),
            executor.submit(compute_density_part5_five_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 5-Node: Medium Configuration
# ------------------------------------------------------------------------------

def sampling_five_medium(seed, N=100):
    """
    Samples from the 5-node medium density configuration[cite: 9].
    Introduces wider mixtures for Node B and non-linear conditional dependencies for C and E[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 5))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 3) # A (Marginal Gaussian)
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 1] = np.random.normal(-8, 1) # B (Marginal Complex Mixture)
        elif u <= 0.5:
            sample[i, 1] = np.random.normal(8, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-4, 0.5)
        else:
            sample[i, 1] = np.random.normal(4, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 1]**2 + abs(2*sample[i, 0]*sample[i, 1])
        u = np.random.uniform(size=1)
        if u <= sample[i, 0]**2/weights_sum:
            sample[i, 2] = -0.5 * sample[i, 0] + np.random.normal(0, 1) # C | A, B
        elif u <= (sample[i, 0]**2 + sample[i, 1]**2)/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 1] + np.random.normal(0, 1)
        else:
            sample[i, 2] = np.random.normal(0, 1)

        sample[i, 3] = np.random.normal(0.5*sample[i, 2], 0.5) # D | C
        
        u = np.random.uniform(size=1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3]/3)):
            sample[i, 4] = np.random.normal(-2, 0.5) # E | D
        else:
            sample[i, 4] = np.random.normal(2, 0.5)

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_medium(x):
    return scipy.stats.norm(0, 3).pdf(x.iloc[0])

def compute_density_part2_five_medium(x):
    return 0.25 * scipy.stats.norm(-8, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(8, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(4, 0.5).pdf(x.iloc[1])

def compute_density_part3_five_medium(x):
    weights_sum = x.iloc[0]**2 + x.iloc[1]**2 + abs(2 * x.iloc[0] * x.iloc[1])
    return (scipy.stats.norm(-0.5 * x.iloc[0], 1).pdf(x.iloc[2]) * x.iloc[0]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[1], 1).pdf(x.iloc[2]) * x.iloc[1]**2 / weights_sum +
            scipy.stats.norm(0, 1).pdf(x.iloc[2]) * abs(2 * x.iloc[0] * x.iloc[1]) / weights_sum)

def compute_density_part4_five_medium(x):
    return scipy.stats.norm(0.5 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_medium(x):
    return (1 / (1 + math.exp(-1 * x.iloc[3] / 3)) * scipy.stats.norm(-2, 0.5).pdf(x.iloc[4]) +
            (1 - 1 / (1 + math.exp(-1 * x.iloc[3] / 3))) * scipy.stats.norm(2, 0.5).pdf(x.iloc[4]))

def log_density_five_medium(x):
    """Aggregates partial densities to compute the true joint log-density for 5-node medium configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_medium, x),
            executor.submit(compute_density_part2_five_medium, x),
            executor.submit(compute_density_part3_five_medium, x),
            executor.submit(compute_density_part4_five_medium, x),
            executor.submit(compute_density_part5_five_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 5-Node: Rough Configuration
# ------------------------------------------------------------------------------

def sampling_five_rough(seed, N=100):
    """
    Samples from the 5-node rough density configuration[cite: 9].
    Features highly irregular mixtures and sharp non-linear thresholds for conditional nodes[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 5))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 3) # A
        u = np.random.uniform(size=1)
        if u <= 0.2:
            sample[i, 1] = np.random.normal(-8, 1) # B (Marginal 5-part Mixture)
        elif u <= 0.4:
            sample[i, 1] = np.random.normal(8, 1)
        elif u <= 0.6:
            sample[i, 1] = np.random.normal(-4, 0.5)
        elif u <= 0.8:
            sample[i, 1] = np.random.normal(0, 0.5)
        else:
            sample[i, 1] = np.random.normal(4, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 1]**2 + abs(sample[i, 1]) + abs(sample[i, 0])
        u = np.random.uniform(size=1)
        if u <= sample[i, 0]**2/weights_sum:
            sample[i, 2] = -0.5 * sample[i, 0]**2 + np.random.normal(0, 1) # C | A, B
        elif u <= (sample[i, 0]**2 + sample[i, 1]**2)/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 1]**2 + np.random.normal(0, 1)
        elif u <= (sample[i, 0]**2 + sample[i, 1]**2 + abs(sample[i, 0]))/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 0] + np.random.normal(0, 1)
        else:
            sample[i, 2] = -0.5 * sample[i, 1] + np.random.normal(0, 1)

        sample[i, 3] = np.random.normal(0.5*sample[i, 2], 0.5) # D | C
        
        u = np.random.uniform(size=1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3]/3))/2:
            sample[i, 4] = np.random.normal(-2, 0.5) # E | D
        elif u <= 1/(1 + math.exp(-1 * sample[i, 3]/3)):
            sample[i, 4] = np.random.normal(0, 0.5)
        else:
            sample[i, 4] = np.random.normal(2, 0.5)

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_rough(x):
    return scipy.stats.norm(0, 3).pdf(x.iloc[0])

def compute_density_part2_five_rough(x):
    return 0.2 * scipy.stats.norm(-8, 1).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(8, 1).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(0, 0.5).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(4, 0.5).pdf(x.iloc[1])

def compute_density_part3_five_rough(x):
    weights_sum = x.iloc[0]**2 + x.iloc[1]**2 + abs(x.iloc[1]) + abs(x.iloc[0])
    return (scipy.stats.norm(-0.5 * x.iloc[0]**2, 1).pdf(x.iloc[2]) * x.iloc[0]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[1]**2, 1).pdf(x.iloc[2]) * x.iloc[1]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[0], 1).pdf(x.iloc[2]) * abs(x.iloc[0]) / weights_sum +
            scipy.stats.norm(-0.5 * x.iloc[1], 1).pdf(x.iloc[2]) * abs(x.iloc[1]) / weights_sum)

def compute_density_part4_five_rough(x):
    return scipy.stats.norm(0.5 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_rough(x):
    return 1 / (1 + math.exp(-1 * x.iloc[3] / 3))/2 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[4]) + 1 / (1 + math.exp(-1 * x.iloc[3] / 3))/2 * scipy.stats.norm(0, 0.5).pdf(x.iloc[4]) + (1 - 1 / (1 + math.exp(-1 * x.iloc[3] / 3))) * scipy.stats.norm(2, 0.5).pdf(x.iloc[4])

def log_density_five_rough(x):
    """Aggregates partial densities to compute the true joint log-density for 5-node rough configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_rough, x),
            executor.submit(compute_density_part2_five_rough, x),
            executor.submit(compute_density_part3_five_rough, x),
            executor.submit(compute_density_part4_five_rough, x),
            executor.submit(compute_density_part5_five_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 5-Node: Fully Non-Parametric Configuration
# ------------------------------------------------------------------------------

def sampling_five_nonparametric(seed, N=100):
    """
    Samples from the 5-node fully non-parametric density configuration[cite: 9].
    All nodes use complex, multi-modal, or highly non-linear distributions[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 5))
    for i in range(0, N):
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 0] = np.random.normal(-4, 0.5) # A (Marginal)
        elif u <= 0.5:
            sample[i, 0] = np.random.normal(-2, 0.5)
        elif u <= 0.75:
            sample[i, 0] = np.random.normal(2, 0.5)
        else:
            sample[i, 0] = np.random.normal(4, 0.5)

        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(-2, 2) # B (Marginal)
        else:
            sample[i, 1] = np.random.normal(2, 2)

        sample[i, 2] = sample[i, 0]*sample[i, 1] + np.random.normal(0, 1) # C | A, B
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 3] = np.random.normal(10 + 0.8*sample[i, 2], 0.5) # D | C
        else:
            sample[i, 3] = np.random.normal(10 - 0.8*sample[i, 2], 0.5)

        sample[i, 4] = 1/(1 + math.exp(-1 * sample[i, 3])) + np.random.normal(0, 0.5) # E | D
        
    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_nonparametric(x):
    return 0.25 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(2, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(4, 0.5).pdf(x.iloc[0])

def compute_density_part2_five_nonparametric(x):
    return 0.5 * scipy.stats.norm(-2, 2).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(2, 2).pdf(x.iloc[1])

def compute_density_part3_five_nonparametric(x):
    return scipy.stats.norm(x.iloc[0] * x.iloc[1], 1).pdf(x.iloc[2])

def compute_density_part4_five_nonparametric(x):
    return 0.5 * scipy.stats.norm(10 + 0.8 * x.iloc[2], 0.5).pdf(x.iloc[3]) + 0.5 * scipy.stats.norm(10 - 0.8 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_nonparametric(x):
    return scipy.stats.norm(1 / (1 + math.exp(-1 * x.iloc[3])), 0.5).pdf(x.iloc[4])

def log_density_five_nonparametric(x):
    """Aggregates partial densities to compute the true joint log-density for 5-node nonparametric configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_nonparametric, x),
            executor.submit(compute_density_part2_five_nonparametric, x),
            executor.submit(compute_density_part3_five_nonparametric, x),
            executor.submit(compute_density_part4_five_nonparametric, x),
            executor.submit(compute_density_part5_five_nonparametric, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ==============================================================================
# 10-NODE NETWORKS
# ==============================================================================
"""
10-Node Network Structure:
- Node A (Index 0): Marginal
- Node B (Index 1): Marginal
- Node C (Index 2): Conditional on B
- Node D (Index 3): Conditional on A
- Node E (Index 4): Conditional on A
- Node F (Index 5): Conditional on A, B, E
- Node G (Index 6): Conditional on B, C, F, H (via relationships in sampling logic)
- Node H (Index 7): Conditional on C, D
- Node I (Index 8): Conditional on C
- Node J (Index 9): Conditional on E, F, G, H, I
"""

# ------------------------------------------------------------------------------
# 10-Node: Smooth Configuration
# ------------------------------------------------------------------------------

def sampling_ten_smooth(seed, N=100):
    """
    Samples from the 10-node smooth density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1) # A (Marginal)
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(0, 1) # B (Marginal Mixture)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-2, 0.5)
        else:
            sample[i, 1] = np.random.normal(2, 0.5)

        sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1) # C | B
        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5) # D | A
        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5) # E | A
        sample[i, 5] = sample[i, 0]*sample[i, 1]*sample[i, 4] + np.random.normal(0, 0.5) # F | A, B, E
        sample[i, 7] = sample[i, 2]**2 + sample[i, 3] + np.random.normal(0, 0.5) # H | C, D
        sample[i, 6] = sample[i, 1]*sample[i, 2]/10 - sample[i, 5]*sample[i, 7]/10 + np.random.normal(0, 1) # G | B, C, F, H
        sample[i, 8] = np.random.normal(sample[i, 2], 1) # I | C
        sample[i, 9] = 1/(1 + math.exp(-1 * sample[i, 4])) + 1/(1 + math.exp(-1 * sample[i, 5]))*sample[i, 7] - sample[i, 6]**2 + sample[i, 8]**2 + np.random.normal(0, 2) # J | E, F, G, H, I

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])

def compute_density_part1_ten_smooth(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.5 * scipy.stats.norm(0, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 0.5).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_ten_smooth(x):
    return scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2])

def compute_density_part3_ten_smooth(x):
    return scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])

def compute_density_part4_ten_smooth(x):
    return scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])

def compute_density_part5_ten_smooth(x):
    density = scipy.stats.norm(x.iloc[0]*x.iloc[1]*x.iloc[4], 0.5).pdf(x.iloc[5])
    density *= scipy.stats.norm(x.iloc[2]**2 + x.iloc[3], 0.5).pdf(x.iloc[7])
    return density

def compute_density_part6_ten_smooth(x):
    density = scipy.stats.norm(x.iloc[1]*x.iloc[2]/10 - x.iloc[5]*x.iloc[7]/10, 1).pdf(x.iloc[6])
    density *= scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[4])) + 1/(1 + math.exp(-1 * x.iloc[5]))*x.iloc[7] - x.iloc[6]**2 + x.iloc[8]**2, 2).pdf(x.iloc[9])
    return density

def log_density_ten_smooth(x):
    """Aggregates partial densities to compute the true joint log-density for 10-node smooth configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_smooth, x),
            executor.submit(compute_density_part2_ten_smooth, x),
            executor.submit(compute_density_part3_ten_smooth, x),
            executor.submit(compute_density_part4_ten_smooth, x),
            executor.submit(compute_density_part5_ten_smooth, x),
            executor.submit(compute_density_part6_ten_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4] * results[5]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 10-Node: Medium Configuration
# ------------------------------------------------------------------------------

def sampling_ten_medium(seed, N=100):
    """
    Samples from the 10-node medium density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1) # A
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(0, 1) # B
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-2, 1)
        else:
            sample[i, 1] = np.random.normal(2, 1)

        sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1) # C | B
        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5) # D | A
        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5) # E | A

        weights_sum = abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5)
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 0] - 1)/weights_sum:
            sample[i, 5] = np.random.normal(-2, 0.5) # F | A, B, E
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]))/weights_sum:
            sample[i, 5] = np.random.normal(2, 0.5)
        else:
            sample[i, 5] = np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 2]) + abs(sample[i, 3])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 2])/weights_sum:
            sample[i, 7] = np.random.normal(-2, 1) # H | C, D
        else:
            sample[i, 7] = np.random.normal(2, 1)

        weights_sum = abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]) + abs(sample[i, 7])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 1])/weights_sum:
            sample[i, 6] = np.random.normal(-4, 0.5) # G | B, C, F, H
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]))/weights_sum:
            sample[i, 6] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 6] = np.random.normal(2, 0.5)
        else:   
            sample[i, 6] = np.random.normal(4, 0.5)
        
        sample[i, 8] = np.random.normal(sample[i, 2], 1) # I | C

        weights_sum = abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 4])/weights_sum:
            sample[i, 9] = np.random.normal(-4, 0.5) # J | E, F, G, H, I
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 9] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]))/weights_sum:
            sample[i, 9] = np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]))/weights_sum:
            sample[i, 9] = np.random.normal(2, 0.5)
        else:
            sample[i, 9] = np.random.normal(4, 0.5)

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])

def compute_density_part1_ten_medium(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.25 * scipy.stats.norm(-2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 1).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(0, 1).pdf(x.iloc[1])
    density *= scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2])
    density *= scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])
    return density

def compute_density_part2_ten_medium(x):
    weights_sum = abs(x.iloc[0] - 1) + abs(x.iloc[1]) + abs(x.iloc[4] - 0.5)
    density = abs(x.iloc[0] - 1)/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[1])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[4] - 0.5)/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part3_ten_medium(x):
    weights_sum = abs(x.iloc[2]) + abs(x.iloc[3])
    density = abs(x.iloc[2])/weights_sum * scipy.stats.norm(-2, 1).pdf(x.iloc[7]) + abs(x.iloc[3])/weights_sum * scipy.stats.norm(2, 1).pdf(x.iloc[7])
    return density

def compute_density_part4_ten_medium(x):
    weights_sum = abs(x.iloc[1]) + abs(x.iloc[2]) + abs(x.iloc[5]) + abs(x.iloc[7])
    density = abs(x.iloc[1])/weights_sum * scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + abs(x.iloc[2])/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_ten_medium(x):
    return scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8])

def compute_density_part6_ten_medium(x):
    weights_sum = abs(x.iloc[4]) + abs(x.iloc[5]) + abs(x.iloc[6]) + abs(x.iloc[7]) + abs(x.iloc[8])
    density = abs(x.iloc[4])/weights_sum * scipy.stats.norm(-4, 0.5).pdf(x.iloc[9]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[6])/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[9]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[8])/weights_sum * scipy.stats.norm(4, 0.5).pdf(x.iloc[9])
    return density

def log_density_ten_medium(x):
    """Aggregates partial densities to compute the true joint log-density for 10-node medium configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_medium, x),
            executor.submit(compute_density_part2_ten_medium, x),
            executor.submit(compute_density_part3_ten_medium, x),
            executor.submit(compute_density_part4_ten_medium, x),
            executor.submit(compute_density_part5_ten_medium, x),
            executor.submit(compute_density_part6_ten_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4] * results[5]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 10-Node: Rough Configuration
# ------------------------------------------------------------------------------

def sampling_ten_rough(seed, N=100):
    """
    Samples from the 10-node rough density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1) # A
        
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 1] = np.random.normal(0, 1) # B
        elif u <= 0.5:
            sample[i, 1] = np.random.normal(-2, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(2, 1)
        else:  
            sample[i, 1] = np.random.normal(5, 1)

        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1) # C | B
        elif u <= 0.5:
            sample[i, 2] = np.random.normal(5 + sample[i, 1]**2, 1)
        else:
            sample[i, 2] = np.random.normal(5 + sample[i, 1]**2/100, 0.5)

        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5) # D | A
        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5) # E | A

        weights_sum = abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5) + 5
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 0] - 1)/weights_sum:
            sample[i, 5] = np.random.normal(-2, 0.5) # F | A, B, E
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]))/weights_sum:
            sample[i, 5] = np.random.normal(2, 0.5)
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5))/weights_sum:
            sample[i, 5] = np.random.normal(0, 0.5)
        else:
            sample[i, 5] = sample[i, 0] + sample[i, 1] + sample[i, 4] + np.random.normal(0, 0.25)

        weights_sum = abs(sample[i, 2]) + abs(sample[i, 3]) + abs(sample[i, 2]*sample[i, 3])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 2])/weights_sum:
            sample[i, 7] = np.random.normal(4, 1) # H | C, D
        elif u <= (abs(sample[i, 2]) + abs(sample[i, 3]))/weights_sum:
            sample[i, 7] = np.random.normal(-4, 1)
        else:
            sample[i, 7] = sample[i, 2]*sample[i, 3] + np.random.normal(0, 0.25)

        weights_sum = abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 1]) / weights_sum:
            sample[i, 6] = sample[i, 1]**3 + np.random.normal(0, 0.5) # G | B, C, F, H
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2])) / weights_sum:
            sample[i, 6] = sample[i, 2]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5])) / weights_sum:
            sample[i, 6] = sample[i, 5]**2 + np.random.normal(0, 0.5)
        else:
            sample[i, 6] = -2 * sample[i, 5] * sample[i, 7] + np.random.normal(0, 0.5)
        
        sample[i, 8] = np.random.normal(sample[i, 2], 1) # I | C

        weights_sum = abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8]) + 5
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 4])/weights_sum:
            sample[i, 9] = sample[i, 4]*sample[i, 5] + np.random.normal(0, 0.5) # J | E, F, G, H, I
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 9] = sample[i, 5]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]))/weights_sum:
            sample[i, 9] = -(1/(1 + math.exp(-1 * sample[i, 6]/100)) + 1/(1 + math.exp(-1 * sample[i, 5]/100))) + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]))/weights_sum:
            sample[i, 9] = -sample[i, 7]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8]))/weights_sum:
            sample[i, 9] = 1/(1 + math.exp(-1 * sample[i, 8])) + np.random.normal(0, 0.5)
        else:
            sample[i, 9] = np.random.normal(weights_sum/100, 0.25)

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])

def compute_density_part1_ten_rough(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.25 * scipy.stats.norm(0, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(5, 1).pdf(x.iloc[1])
    density *= 0.25 * scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2]) + 0.25 * scipy.stats.norm(5 + x.iloc[1]**2, 1).pdf(x.iloc[2]) + 0.5 * scipy.stats.norm(5 + x.iloc[1]**2/100, 0.5).pdf(x.iloc[2])
    density *= scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])
    return density

def compute_density_part2_ten_rough(x):
    weights_sum = abs(x.iloc[0] - 1) + abs(x.iloc[1]) + abs(x.iloc[4] - 0.5) + 5
    density = abs(x.iloc[0] - 1)/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[1])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[4] - 0.5)/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[5]) + 5/weights_sum * scipy.stats.norm(x.iloc[0] + x.iloc[1] + x.iloc[4], 0.25).pdf(x.iloc[5])
    return density

def compute_density_part3_ten_rough(x):
    weights_sum = abs(x.iloc[2]) + abs(x.iloc[3]) + abs(x.iloc[2]*x.iloc[3])
    density = abs(x.iloc[2])/weights_sum * scipy.stats.norm(4, 1).pdf(x.iloc[7]) + abs(x.iloc[3])/weights_sum * scipy.stats.norm(-4, 1).pdf(x.iloc[7]) + abs(x.iloc[2]*x.iloc[3])/weights_sum * scipy.stats.norm(x.iloc[2]*x.iloc[3], 0.25).pdf(x.iloc[7])
    return density

def compute_density_part4_ten_rough(x):
    weights_sum = abs(x.iloc[1]) + abs(x.iloc[2]) + abs(x.iloc[5]) + abs(x.iloc[7])
    density = abs(x.iloc[1])/weights_sum * scipy.stats.norm(x.iloc[1]**3, 0.5).pdf(x.iloc[6]) + abs(x.iloc[2])/weights_sum * scipy.stats.norm(x.iloc[2]**2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(x.iloc[5]**2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(-2 * x.iloc[7] * x.iloc[5], 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_ten_rough(x):
    return scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8])

def compute_density_part6_ten_rough(x):
    weights_sum = abs(x.iloc[4]) + abs(x.iloc[5]) + abs(x.iloc[6]) + abs(x.iloc[7]) + abs(x.iloc[8]) + 5
    density = abs(x.iloc[4])/weights_sum * scipy.stats.norm(x.iloc[4]*x.iloc[5], 0.5).pdf(x.iloc[9]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(x.iloc[5]**2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[6])/weights_sum * scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6]/100)) + 1/(1 + math.exp(-1 * x.iloc[5]/100))), 0.5).pdf(x.iloc[9]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(-x.iloc[7]**2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[8])/weights_sum * scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[8])), 0.5).pdf(x.iloc[9]) + 5/weights_sum * scipy.stats.norm(weights_sum/100, 0.25).pdf(x.iloc[9])
    return density

def log_density_ten_rough(x):
    """Aggregates partial densities to compute the true joint log-density for 10-node rough configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_rough, x),
            executor.submit(compute_density_part2_ten_rough, x),
            executor.submit(compute_density_part3_ten_rough, x),
            executor.submit(compute_density_part4_ten_rough, x),
            executor.submit(compute_density_part5_ten_rough, x),
            executor.submit(compute_density_part6_ten_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4] * results[5]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 10-Node: Fully Non-Parametric Configuration
# ------------------------------------------------------------------------------

def sampling_ten_nonparametric(seed, N=100):
    """
    Samples from the 10-node fully non-parametric density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 0] = np.random.normal(-4, 0.5) # A (Marginal)
        elif u <= 0.5:
            sample[i, 0] = np.random.normal(-2, 0.5)
        elif u <= 0.75:
            sample[i, 0] = np.random.normal(2, 0.5)
        else:
            sample[i, 0] = np.random.normal(4, 0.5)
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(0, 1) # B (Marginal)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-2, 0.5)
        else:
            sample[i, 1] = np.random.normal(2, 0.5)

        sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1) # C | B

        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5) # D | A
        else:
            sample[i, 3] = np.random.normal(2 - 0.5*sample[i, 0], 0.5)

        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 4] = np.random.normal(sample[i, 0]**2, 0.5) # E | A
        else:
            sample[i, 4] = np.random.normal(-sample[i, 0]**2, 0.5)

        sample[i, 5] = sample[i, 0]*sample[i, 1]*sample[i, 4] + np.random.normal(0, 0.5) # F | A, B, E
        sample[i, 7] = sample[i, 2]**2 + sample[i, 3] + np.random.normal(0, 0.5) # H | C, D
        sample[i, 6] = sample[i, 1]*sample[i, 2]/10 - sample[i, 5]*sample[i, 7]/10 + np.random.normal(0, 1) # G | B, C, F, H
        
        u = np.random.uniform(size=1)
        if u <= 0.3:
            sample[i, 8] = np.random.normal(sample[i, 2], 1) # I | C
        elif u <= 0.6:
            sample[i, 8] = np.random.normal(2*sample[i, 2], 1)
        else:
            sample[i, 8] = np.random.normal(-2*sample[i, 2], 1)

        sample[i, 9] = 1/(1 + math.exp(-1 * sample[i, 4])) + 1/(1 + math.exp(-1 * sample[i, 5]))*sample[i, 7] - sample[i, 6]**2 + sample[i, 8]**2 + np.random.normal(0, 2) # J | E, F, G, H, I

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])

def compute_density_part1_ten_nonparametric(x):
    density = 0.25 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(2, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(4, 0.5).pdf(x.iloc[0])
    density *= 0.5 * scipy.stats.norm(0, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 0.5).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_ten_nonparametric(x):
    return scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2])

def compute_density_part3_ten_nonparametric(x):
    return 0.5 * scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3]) + 0.5 * scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])

def compute_density_part4_ten_nonparametric(x):
    return 0.5 * scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[4]) + 0.5 * scipy.stats.norm(-x.iloc[0]**2, 0.5).pdf(x.iloc[4])

def compute_density_part5_ten_nonparametric(x):
    density = scipy.stats.norm(x.iloc[0]*x.iloc[1]*x.iloc[4], 0.5).pdf(x.iloc[5])
    density *= scipy.stats.norm(x.iloc[2]**2 + x.iloc[3], 0.5).pdf(x.iloc[7])
    return density

def compute_density_part6_ten_nonparametric(x):
    density = scipy.stats.norm(x.iloc[1]*x.iloc[2]/10 - x.iloc[5]*x.iloc[7]/10, 1).pdf(x.iloc[6])       
    density *= 0.3 * scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8]) + 0.3 * scipy.stats.norm(2*x.iloc[2], 1).pdf(x.iloc[8]) + 0.4 * scipy.stats.norm(-2*x.iloc[2], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[4])) + 1/(1 + math.exp(-1 * x.iloc[5]))*x.iloc[7] - x.iloc[6]**2 + x.iloc[8]**2, 2).pdf(x.iloc[9])
    return density

def log_density_ten_nonparametric(x):
    """Aggregates partial densities to compute the true joint log-density for 10-node nonparametric configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_nonparametric, x),
            executor.submit(compute_density_part2_ten_nonparametric, x),
            executor.submit(compute_density_part3_ten_nonparametric, x),
            executor.submit(compute_density_part4_ten_nonparametric, x),
            executor.submit(compute_density_part5_ten_nonparametric, x),
            executor.submit(compute_density_part6_ten_nonparametric, x)
        ]
        results = [future.result() for future in futures]

    density = results[0] * results[1] * results[2] * results[3] * results[4] * results[5]
    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ==============================================================================
# 15-NODE NETWORKS
# ==============================================================================
"""
15-Node Network Structure:
- Node A (Index 0): Marginal
- Node B (Index 1): Conditional on A
- Node C (Index 2): Conditional on D, B
- Node D (Index 3): Marginal
- Node E (Index 4): Marginal
- Node F (Index 5): Conditional on A
- Node G (Index 6): Conditional on A, C, H
- Node H (Index 7): Conditional on C
- Node I (Index 8): Conditional on D, E
- Node J (Index 9): Conditional on E
- Node K (Index 10): Marginal
- Node L (Index 11): Conditional on G, F, M, K
- Node M (Index 12): Conditional on O, K, N, I, H
- Node N (Index 13): Conditional on H, I, J
- Node O (Index 14): Marginal
"""

# ------------------------------------------------------------------------------
# 15-Node: Smooth Configuration
# ------------------------------------------------------------------------------

def sampling_fifteen_smooth(seed, N=100):
    """
    Samples from the 15-node smooth density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2) # A (Marginal)
        sample[i, 1] = 0.01 * sample[i, 0]**2 + np.random.normal(0, 0.5) # B | A

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 3] = np.random.normal(-4, 0.5) # D (Marginal)
        elif u <= 2/3:
            sample[i, 3] = np.random.normal(0, 1)
        else:
            sample[i, 3] = np.random.normal(4, 0.5)
        
        sample[i, 2] = 1 - 0.5*sample[i, 3] + 0.5*sample[i, 1] + np.random.normal(0, 1) # C | D, B

        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i, 4] = np.random.normal(-10, 2) # E (Marginal)
        else:
            sample[i, 4] = np.random.normal(10, 2)

        sample[i, 5] = 1/(1 + math.exp(-1 * sample[i, 0])) + np.random.normal(0, 0.5) # F | A
        sample[i, 7] = 1/(1 + math.exp(-1 * sample[i, 2])) + np.random.normal(0, 2) # H | C
        sample[i, 6] = 0.01*sample[i, 0]**2 + 0.01*sample[i, 2]**2 - 0.02*sample[i, 2]*sample[i, 7] + np.random.normal(0, 2) # G | A, C, H
        sample[i, 8] = 0.01*sample[i, 3]*sample[i, 4] + np.random.normal(0, 1) # I | D, E
        sample[i, 9] = 0.5 * sample[i, 4] + np.random.normal(0, 2) # J | E

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2) # K (Marginal)
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 14] = np.random.normal(-10, 2) # O (Marginal)
        else:
            sample[i, 14] = np.random.normal(0, 1)
        
        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) # N | H, I, J
        sample[i, 12] = 0.01*sample[i, 14]**3 - 0.01*sample[i, 10]**2 + 0.01*sample[i, 13]**2 - 0.02*sample[i, 8]**2 + 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5) # M | O, K, N, I, H
        sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5])) - 0.01*sample[i, 12]**2 + 0.01*sample[i, 10]**2 + np.random.normal(0, 2) # L | G, F, M, K

    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])

def compute_density_part1_fifteen_smooth(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= scipy.stats.norm(0.01*x.iloc[0]**2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_smooth(x):
    density = (1/3)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(4, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_smooth(x):
    density = (1/4)*scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + (3/4)*scipy.stats.norm(10, 2).pdf(x.iloc[4])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[0])), 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_smooth(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[2])), 2).pdf(x.iloc[7])
    density *= scipy.stats.norm(0.01*x.iloc[0]**2 + 0.01*x.iloc[2]**2 - 0.02*x.iloc[2]*x.iloc[7], 2).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_smooth(x):
    density = scipy.stats.norm(0.01*x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(0.5 * x.iloc[4], 2).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_smooth(x):
    density = (2/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10])
    density *= (2/3)*scipy.stats.norm(-10, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_smooth(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    density *= scipy.stats.norm(0.01*x.iloc[14]**3 - 0.01*x.iloc[10]**2 + 0.01*x.iloc[13]**2 - 0.02*x.iloc[8]**2 + 1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_smooth(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5])) - 0.01*x.iloc[12]**2 + 0.01*x.iloc[10]**2, 2).pdf(x.iloc[11])
    return density

def log_density_fifteen_smooth(x):
    """Aggregates partial densities to compute the true joint log-density for 15-node smooth configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_smooth, x),
            executor.submit(compute_density_part2_fifteen_smooth, x),
            executor.submit(compute_density_part3_fifteen_smooth, x),
            executor.submit(compute_density_part4_fifteen_smooth, x),
            executor.submit(compute_density_part5_fifteen_smooth, x),
            executor.submit(compute_density_part6_fifteen_smooth, x),
            executor.submit(compute_density_part7_fifteen_smooth, x),
            executor.submit(compute_density_part8_fifteen_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 15-Node: Medium Configuration
# ------------------------------------------------------------------------------

def sampling_fifteen_medium(seed, N=100):
    """
    Samples from the 15-node medium density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2) # A

        u = np.random.uniform(0, 1)
        if u <= 0.5:
            sample[i, 1] = sample[i, 0]**2 + np.random.normal(0, 0.5) # B | A
        else:
            sample[i, 1] = -sample[i, 0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 3] = np.random.normal(-4, 0.5) # D
        elif u <= 2/3:
            sample[i, 3] = np.random.normal(0, 1)
        else:
            sample[i, 3] = np.random.normal(4, 0.5)
        
        sample[i, 2] = 1 - 0.5*sample[i, 3] + 0.5*sample[i, 1] + np.random.normal(0, 1) # C | D, B

        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i, 4] = np.random.normal(-10, 2) # E
        elif u <= 0.5:
            sample[i, 4] = np.random.normal(-3, 1)
        elif u <= 0.75:
            sample[i, 4] = np.random.normal(3, 1)
        else:
            sample[i, 4] = np.random.normal(10, 2)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 0])/10)/2 :
            sample[i, 5] = sample[i, 0] + np.random.normal(0, 0.5) # F | A
        elif u <= 1/(1 + math.exp(-1 * sample[i, 0])/10) :
            sample[i, 5] = -sample[i, 0] + np.random.normal(0, 0.5)
        else:
            sample[i, 5] = sample[i, 0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)/2 :
            sample[i, 7] = sample[i, 2] + np.random.normal(0, 0.5) # H | C
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10) :
            sample[i, 7] = -sample[i, 2] + np.random.normal(0, 0.5)
        else:
            sample[i, 7] = sample[i, 2]**2 + np.random.normal(0, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 2]**2 + abs(-2*sample[i, 2]*sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= sample[i, 0]**2/weights_sum :
            sample[i, 6] = np.random.normal(-4, 0.5) # G | A, C, H
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2)/weights_sum :
            sample[i, 6] = np.random.normal(0, 1)
        else:
            sample[i, 6] = np.random.normal(4, 0.5)
        
        weights_sum = abs(sample[i, 3]) + abs(sample[i, 4])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 3])/weights_sum :
            sample[i, 8] = -sample[i, 3]*sample[i, 4] + np.random.normal(0, 1) # I | D, E
        else:
            sample[i, 8] = sample[i, 3]*sample[i, 4] + np.random.normal(0, 1)

        sample[i, 9] = 2 * sample[i, 4] + np.random.normal(0, 0.5) # J | E

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2) # K
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 14] = np.random.normal(-10, 2) # O
        else:
            sample[i, 14] = np.random.normal(0, 1)

        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) # N | H, I, J

        weights_sum = abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 14])/weights_sum :
            sample[i, 12] = sample[i, 14]**3 + np.random.normal(0, 0.5) # M | O, K, N, I, H
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 12] = sample[i, 10]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = sample[i, 13]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]))/weights_sum :
            sample[i, 12] = -2*sample[i, 8]**2 + np.random.normal(0, 0.5)
        else:
            sample[i, 12] = 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 6])/weights_sum :
            sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + sample[i, 12] + np.random.normal(0, 2) # L | G, F, M, K
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]))/weights_sum :
            sample[i, 11] = -(1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5]))) + np.random.normal(0, 2)  
        else:
            sample[i, 11] = sample[i, 10]**2 + np.random.normal(0, 1)
              
    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])

def compute_density_part1_fifteen_medium(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= 0.5 * scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(-x.iloc[0]**2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_medium(x):
    density = (1/3)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(4, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_medium(x):
    density = 0.25*scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(-3, 1).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(3, 1).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(10, 2).pdf(x.iloc[4])
    density *= (1/(1 + math.exp(-1 * x.iloc[0])/10)/2)*scipy.stats.norm(x.iloc[0], 0.5).pdf(x.iloc[5]) + (1/(1 + math.exp(-1 * x.iloc[0])/10)/2)*scipy.stats.norm(-x.iloc[0], 0.5).pdf(x.iloc[5]) + (1 - 1/(1 + math.exp(-1 * x.iloc[0])/10))*scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_medium(x):
    density = (1/(1 + math.exp(-1 * x.iloc[2])/10)/2)*scipy.stats.norm(x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/2)*scipy.stats.norm(-x.iloc[2], 0.5).pdf(x.iloc[7]) + (1 - 1/(1 + math.exp(-1 * x.iloc[2])/10))*scipy.stats.norm(x.iloc[2]**2, 0.5).pdf(x.iloc[7])
    weights_sum = x.iloc[0]**2 + x.iloc[2]**2 + abs(-2*x.iloc[2]*x.iloc[7])
    density *= (x.iloc[0]**2/weights_sum)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + (x.iloc[2]**2/weights_sum)*scipy.stats.norm(0, 1).pdf(x.iloc[6]) + (abs(-2*x.iloc[2]*x.iloc[7])/weights_sum)*scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_medium(x):
    density = (abs(x.iloc[3])/(abs(x.iloc[3]) + abs(x.iloc[4])))*scipy.stats.norm(-x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8]) + (abs(x.iloc[4])/(abs(x.iloc[3]) + abs(x.iloc[4])))*scipy.stats.norm(x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(2 * x.iloc[4], 0.5).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_medium(x):
    density = (2/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10])
    density *= (2/3)*scipy.stats.norm(-10, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_medium(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    weights_sum = abs(x.iloc[14]) + abs(x.iloc[10]) + abs(x.iloc[13]) + abs(x.iloc[8]) + abs(x.iloc[7])
    density *= (abs(x.iloc[14])/weights_sum)*scipy.stats.norm(x.iloc[14]**3, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[13])/weights_sum)*scipy.stats.norm(x.iloc[13]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[8])/weights_sum)*scipy.stats.norm(-2*x.iloc[8]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_medium(x):
    weights_sum = abs(x.iloc[6]) + abs(x.iloc[5]) + abs(x.iloc[10])
    density = (abs(x.iloc[6])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + x.iloc[12], 2).pdf(x.iloc[11]) + (abs(x.iloc[5])/weights_sum)*scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5]))), 2).pdf(x.iloc[11]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 1).pdf(x.iloc[11])
    return density

def log_density_fifteen_medium(x):
    """Aggregates partial densities to compute the true joint log-density for 15-node medium configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_medium, x),
            executor.submit(compute_density_part2_fifteen_medium, x),
            executor.submit(compute_density_part3_fifteen_medium, x),
            executor.submit(compute_density_part4_fifteen_medium, x),
            executor.submit(compute_density_part5_fifteen_medium, x),
            executor.submit(compute_density_part6_fifteen_medium, x),
            executor.submit(compute_density_part7_fifteen_medium, x),
            executor.submit(compute_density_part8_fifteen_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 15-Node: Rough Configuration
# ------------------------------------------------------------------------------

def sampling_fifteen_rough(seed, N=100):
    """
    Samples from the 15-node rough density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2) # A

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 1] = sample[i, 0]**2 + np.random.normal(0, 0.5) # B | A
        elif u <= 2/3:
            sample[i, 1] = sample[i, 0] + np.random.normal(0, 0.5)
        else:
            sample[i, 1] = -sample[i, 0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/4:
            sample[i, 3] = np.random.normal(-8, 0.5) # D
        elif u <= 2/4:
            sample[i, 3] = np.random.normal(-4, 1)
        elif u <= 3/4:
            sample[i, 3] = np.random.normal(4, 1)
        else:
            sample[i, 3] = np.random.normal(8, 0.5)
        
        sample[i, 2] = 1 - 0.5*sample[i, 3] + 0.5*sample[i, 1] + np.random.normal(0, 1) # C | D, B

        u = np.random.uniform(0, 1)
        if u <= 1/5:
            sample[i, 4] = np.random.normal(-10, 2) # E
        elif u <= 2/5:
            sample[i, 4] = np.random.normal(-3, 1)
        elif u <= 3/5:
            sample[i, 4] = np.random.normal(0, 1)
        elif u <= 4/5:
            sample[i, 4] = np.random.normal(3, 1)
        else:
            sample[i, 4] = np.random.normal(10, 2)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 0])/10)/3 :
            sample[i, 5] = sample[i, 0] + np.random.normal(0, 0.5) # F | A
        elif u <= 1/(1 + math.exp(-1 * sample[i, 0])/10)*2/3 :
            sample[i, 5] = -sample[i, 0] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 0])/10) :
            sample[i, 5] = sample[i, 0]**2/10 + np.random.normal(0, 0.5)
        else:
            sample[i, 5] = -sample[i, 0]**2/10 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)/3 :
            sample[i, 7] = sample[i, 2] + np.random.normal(0, 0.5) # H | C
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)*2/3 :
            sample[i, 7] = -sample[i, 2] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10) :
            sample[i, 7] = sample[i, 2]**2/100 + np.random.normal(0, 0.5)
        else:
            sample[i, 7] = -sample[i, 2]**2/100 + np.random.normal(0, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 2]**2 + abs(sample[i, 2]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= sample[i, 0]**2/weights_sum :
            sample[i, 6] = np.random.normal(-4, 0.5) # G | A, C, H
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2)/weights_sum :
            sample[i, 6] = np.random.normal(-2, 1)
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2 + abs(sample[i, 2]))/weights_sum :
            sample[i, 6] = np.random.normal(2, 1)
        else:
            sample[i, 6] = np.random.normal(4, 0.5)
        
        weights_sum = sample[i, 4]**2 + sample[i, 3]**2 + abs(sample[i, 3]*sample[i, 4]) 
        u = np.random.uniform(0, 1)
        if u <=  sample[i, 4]**2/weights_sum :
            sample[i, 8] = -sample[i, 3]*sample[i, 4]**2 + np.random.normal(0, 1) # I | D, E
        elif u <= (sample[i, 4]**2 + sample[i, 3]**2)/weights_sum :
            sample[i, 8] = -sample[i, 3]**2*sample[i, 4] + np.random.normal(0, 1)
        else:
            sample[i, 8] = sample[i, 3]*sample[i, 4] + np.random.normal(0, 1)

        sample[i, 9] = 2 * sample[i, 4] + np.random.normal(0, 0.5) # J | E

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 10] = np.random.normal(-10, 1) # K
        elif u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2)
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 14] = np.random.normal(-5, 2) # O
        elif u <= 2/3:
            sample[i, 14] = np.random.normal(5, 1)
        else:
            sample[i, 14] = np.random.normal(0, 1)

        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) # N | H, I, J

        weights_sum = abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 14])/weights_sum :
            sample[i, 12] = sample[i, 14]**3 + np.random.normal(0, 0.5) # M | O, K, N, I, H
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 12] = sample[i, 10]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = sample[i, 13]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]))/weights_sum :
            sample[i, 12] = -2*sample[i, 8]**2 + np.random.normal(0, 0.5)
        else:
            sample[i, 12] = 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10]) + abs(sample[i, 6]*sample[i, 5]*sample[i, 10]) 
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 6])/weights_sum :
            sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + sample[i, 12] + np.random.normal(0, 2) # L | G, F, M, K
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]))/weights_sum :
            sample[i, 11] = -(1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5]))) + np.random.normal(0, 2)  
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 11] = sample[i, 10]**2 + np.random.normal(0, 1)
        else: 
            sample[i, 11] = sample[i, 6]*sample[i, 5]*sample[i, 10] + np.random.normal(0, 1)
              
    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])

def compute_density_part1_fifteen_rough(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= 1/3 * scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 1/3 * scipy.stats.norm(-x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 1/3 * scipy.stats.norm(x.iloc[0], 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_rough(x):
    density = (1/4)*scipy.stats.norm(-8, 0.5).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(-4, 1).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(4, 1).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(8, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_rough(x):
    density = 1/5 * scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(-3, 1).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(3, 1).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(10, 2).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(0, 1).pdf(x.iloc[4])
    p = 1 / (1 + math.exp(-1 * x.iloc[0]) / 10)
    density *= (p / 3) * scipy.stats.norm(x.iloc[0], 0.5).pdf(x.iloc[5]) + (p / 3) * scipy.stats.norm(-x.iloc[0], 0.5).pdf(x.iloc[5]) + (p / 3) * scipy.stats.norm(x.iloc[0]**2 / 10, 0.5).pdf(x.iloc[5]) + (1 - p) * scipy.stats.norm(-x.iloc[0]**2 / 10, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_rough(x):
    density = (1/(1 + math.exp(-1 * x.iloc[2])/10)/3)*scipy.stats.norm(x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/3)*scipy.stats.norm(-x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/3) * scipy.stats.norm(x.iloc[2]**2/100, 0.5).pdf(x.iloc[7]) + (1 - 1/(1 + math.exp(-1 * x.iloc[2])/10))*scipy.stats.norm(-x.iloc[2]**2/100, 0.5).pdf(x.iloc[7])
    weights_sum = x.iloc[0]**2 + x.iloc[2]**2 + abs(x.iloc[2]) + abs(x.iloc[7])
    density *= (abs(x.iloc[0]**2)/weights_sum)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + (abs(x.iloc[2]**2)/weights_sum)*scipy.stats.norm(-2, 1).pdf(x.iloc[6]) + (abs(x.iloc[2])/weights_sum)*scipy.stats.norm(2, 1).pdf(x.iloc[6]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_rough(x):
    weights_sum = x.iloc[4]**2 + x.iloc[3]**2 + abs(x.iloc[3]*x.iloc[4]) 
    density = x.iloc[4]**2/weights_sum * scipy.stats.norm(-x.iloc[3]*x.iloc[4]**2, 1).pdf(x.iloc[8]) + x.iloc[3]**2/weights_sum * scipy.stats.norm(-x.iloc[3]**2*x.iloc[4], 1).pdf(x.iloc[8]) + abs(x.iloc[3]*x.iloc[4])/weights_sum * scipy.stats.norm(x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(2 * x.iloc[4], 0.5).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_rough(x):
    density = (1/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(-10, 1).pdf(x.iloc[10])
    density *= (1/3)*scipy.stats.norm(-5, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(5, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_rough(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    weights_sum = abs(x.iloc[14]) + abs(x.iloc[10]) + abs(x.iloc[13]) + abs(x.iloc[8]) + abs(x.iloc[7])
    density *= (abs(x.iloc[14])/weights_sum)*scipy.stats.norm(x.iloc[14]**3, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[13])/weights_sum)*scipy.stats.norm(x.iloc[13]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[8])/weights_sum)*scipy.stats.norm(-2*x.iloc[8]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_rough(x):
    weights_sum = abs(x.iloc[6]) + abs(x.iloc[5]) + abs(x.iloc[10])+ abs(x.iloc[6]*x.iloc[5]*x.iloc[10]) 
    density = (abs(x.iloc[6])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + x.iloc[12], 2).pdf(x.iloc[11]) + (abs(x.iloc[5])/weights_sum)*scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5]))), 2).pdf(x.iloc[11]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 1).pdf(x.iloc[11]) + (abs(x.iloc[6]*x.iloc[5]*x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[6]*x.iloc[5]*x.iloc[10], 1).pdf(x.iloc[11])
    return density

def log_density_fifteen_rough(x):
    """Aggregates partial densities to compute the true joint log-density for 15-node rough configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_rough, x),
            executor.submit(compute_density_part2_fifteen_rough, x),
            executor.submit(compute_density_part3_fifteen_rough, x),
            executor.submit(compute_density_part4_fifteen_rough, x),
            executor.submit(compute_density_part5_fifteen_rough, x),
            executor.submit(compute_density_part6_fifteen_rough, x),
            executor.submit(compute_density_part7_fifteen_rough, x),
            executor.submit(compute_density_part8_fifteen_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


# ------------------------------------------------------------------------------
# 15-Node: Fully Non-Parametric Configuration
# ------------------------------------------------------------------------------

def sampling_fifteen_nonparametric(seed, N=100):
    """
    Samples from the 15-node fully non-parametric density configuration[cite: 9].
    """
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i,0] = np.random.normal(-4, 0.5) # A
        elif u <= 0.5:
            sample[i,0] = np.random.normal(-2, 0.5)
        else:
            sample[i,0] = np.random.normal(2, 1)

        sample[i,1] = 0.01 * sample[i,0]**2 + np.random.normal(0, 0.5) # B | A

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i,3] = np.random.normal(-4, 0.5) # D
        elif u <= 2/3:
            sample[i,3] = np.random.normal(0, 1)
        else:
            sample[i,3] = np.random.normal(4, 0.5)
        
        weights_sum = abs(sample[i, 3]) + abs(sample[i, 1])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 3])/weights_sum :
            sample[i,2] = 1/(1 + math.exp(-1 * sample[i, 3])) + np.random.normal(0, 1) # C | D, B
        elif u <= (abs(sample[i, 3]) + abs(sample[i, 1]))/weights_sum :
            sample[i,2] = 1/(1 + math.exp(-1 * sample[i, 1])) + np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i,4] = np.random.normal(-10, 2) # E
        else:
            sample[i,4] = np.random.normal(10, 2)

        sample[i,5] = 1/(1 + math.exp(-1 * sample[i, 0])) + np.random.normal(0, 0.5) # F | A
        sample[i, 7] = 1/(1 + math.exp(-1 * sample[i, 2])) + np.random.normal(0, 2) # H | C
        sample[i, 6] = 0.01*sample[i, 0]**2 + 0.01*sample[i, 2]**2 - 0.02*sample[i, 2]*sample[i, 7] + np.random.normal(0, 2) # G | A, C, H
        sample[i, 8] = 0.01*sample[i , 3]*sample[i, 4] + np.random.normal(0, 1) # I | D, E

        u = np.random.uniform(0, 1)
        if u <= 0.5:
            sample[i, 9] = -0.1 * sample[i, 4] + np.random.normal(0, 2) # J | E
        else: 
            sample[i, 9] = 0.1 * sample[i, 4] + np.random.normal(0, 2)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2) # K
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 14] = np.random.normal(-10, 2) # O
        else:
            sample[i, 14] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u  <= 0.3:
            sample[i, 13] = np.random.normal(sample[i, 7], 2) # N | H, I, J
        elif u <= 0.6:
            sample[i, 13] = np.random.normal(sample[i, 8], 2)
        else:
            sample[i, 13] = np.random.normal(sample[i, 9], 2)

        sample[i, 12] = 0.01*sample[i, 14]**3 - 0.01*sample[i, 10]**2 + 0.01*sample[i, 13]**2 - 0.02*sample[i, 8]**2 + 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5) # M | O, K, N, I, H
        sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5])) - 0.01*sample[i, 12]**2 + 0.01*sample[i, 10]**2 + np.random.normal(0, 2) # L | G, F, M, K
        
    return pd.DataFrame(sample, columns=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])

def compute_density_part1_fifteen_nonparametric(x):
    density = 0.25 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[0]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[0]) + 0.5 * scipy.stats.norm(2, 1).pdf(x.iloc[0])
    density *= scipy.stats.norm(0.01*x.iloc[0]**2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_nonparametric(x):
    density = (1/3)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(4, 0.5).pdf(x.iloc[3])
    weights_sum = abs(x.iloc[3]) + abs(x.iloc[1])
    density *= (abs(x.iloc[3])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[3])), 1).pdf(x.iloc[2]) + (abs(x.iloc[1])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[1])), 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_nonparametric(x):
    density = (1/4)*scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + (3/4)*scipy.stats.norm(10, 2).pdf(x.iloc[4])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[0])), 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_nonparametric(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[2])), 2).pdf(x.iloc[7])
    density *= scipy.stats.norm(0.01*x.iloc[0]**2 + 0.01*x.iloc[2]**2 - 0.02*x.iloc[2]*x.iloc[7], 2).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_nonparametric(x):
    density = scipy.stats.norm(0.01*x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= 0.5 * scipy.stats.norm(0.1 * x.iloc[4], 2).pdf(x.iloc[9]) + 0.5 * scipy.stats.norm(-0.1 * x.iloc[4], 2).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_nonparametric(x):
    density = (2/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10])
    density *= (2/3)*scipy.stats.norm(-10, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_nonparametric(x):
    density = 0.3 * scipy.stats.norm(x.iloc[7], 2).pdf(x.iloc[13]) + 0.3 * scipy.stats.norm(x.iloc[8], 2).pdf(x.iloc[13]) + 0.4 * scipy.stats.norm(x.iloc[9], 2).pdf(x.iloc[13])
    density *= scipy.stats.norm(0.01*x.iloc[14]**3 - 0.01*x.iloc[10]**2 + 0.01*x.iloc[13]**2 - 0.02*x.iloc[8]**2 + 1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_nonparametric(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5])) - 0.01*x.iloc[12]**2 + 0.01*x.iloc[10]**2, 2).pdf(x.iloc[11])
    return density

def log_density_fifteen_nonparametric(x):
    """Aggregates partial densities to compute the true joint log-density for 15-node nonparametric configuration[cite: 9]."""
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_nonparametric, x),
            executor.submit(compute_density_part2_fifteen_nonparametric, x),
            executor.submit(compute_density_part3_fifteen_nonparametric, x),
            executor.submit(compute_density_part4_fifteen_nonparametric, x),
            executor.submit(compute_density_part5_fifteen_nonparametric, x),
            executor.submit(compute_density_part6_fifteen_nonparametric, x),
            executor.submit(compute_density_part7_fifteen_nonparametric, x),
            executor.submit(compute_density_part8_fifteen_nonparametric, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)