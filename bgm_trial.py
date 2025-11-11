import pandas as pd
import numpy as np
import time
from scipy import stats
from scipy.stats import multivariate_normal, norm, multivariate_t, t
from sklearn.mixture import BayesianGaussianMixture
import pybnesian as pb
import warnings

# ---- Utility for conditional density ----
# ---- Conditional Density Functions ----

def conditional_density_for_row(bgm, y_val, x_val, y_idx=0):
    n_components, n_features = bgm.means_.shape
    y_indices = [y_idx]
    x_indices = [i for i in range(n_features) if i != y_idx]
    if len(x_indices) == 0:
        warnings.warn(f"Empty x_indices for y_idx={y_idx}, n_features={n_features}. Returning density 0.")
        return 0.0
    if x_val.shape[0] != len(x_indices):
        warnings.warn(f"x_val shape {x_val.shape} does not match expected {len(x_indices)}. Returning density 0.")
        return 0.0
    weights = bgm.weights_
    means = bgm.means_
    covs = bgm.covariances_
    pxs = []
    cond_means = []
    cond_vars = []
    for k in range(n_components):
        mu = means[k]
        cov = covs[k]
        mu_y = mu[y_indices]
        mu_x = mu[x_indices]
        cov_yy = cov[np.ix_(y_indices, y_indices)]
        cov_yx = cov[np.ix_(y_indices, x_indices)]
        cov_xy = cov[np.ix_(x_indices, y_indices)]
        cov_xx = cov[np.ix_(x_indices, x_indices)]
        if np.linalg.det(cov_xx) < 1e-8:
            cov_xx += np.eye(cov_xx.shape[0]) * 1e-6
        try:
            inv_cov_xx = np.linalg.inv(cov_xx)
        except np.linalg.LinAlgError:
            warnings.warn(f"Singular cov_xx for component {k}. Skipping component.")
            pxs.append(0.0)
            cond_means.append(0.0)
            cond_vars.append(1.0)
            continue
        mu_cond = mu_y + cov_yx @ inv_cov_xx @ (x_val - mu_x)
        cov_cond = cov_yy - cov_yx @ inv_cov_xx @ cov_xy
        cond_means.append(mu_cond.flatten()[0])
        cond_vars.append(cov_cond.flatten()[0])
        try:
            px = multivariate_normal.pdf(x_val, mean=mu_x, cov=cov_xx)
        except np.linalg.LinAlgError:
            px = 0.0
        pxs.append(px)
    pxs = np.array(pxs)
    if np.sum(pxs) == 0:
        warnings.warn("All marginal densities pxs are zero. Returning density 0.")
        return 0.0
    weights = weights * pxs
    weights = weights / (np.sum(weights) + 1e-10)
    density = 0.0
    for w, m, v in zip(weights, cond_means, cond_vars):
        density += w * norm.pdf(y_val, loc=m, scale=np.sqrt(max(v, 1e-10)))
    return density

def conditional_density_nw_expected(bgm, y_val, x_val, y_idx=0):
    n_components, n_features = bgm.means_.shape
    y_indices = [y_idx]
    x_indices = [i for i in range(n_features) if i != y_idx]
    if len(x_indices) == 0:
        warnings.warn(f"Empty x_indices for y_idx={y_idx}, n_features={n_features}. Returning density 0.")
        return 0.0
    if x_val.shape[0] != len(x_indices):
        warnings.warn(f"x_val shape {x_val.shape} does not match expected {len(x_indices)}. Returning density 0.")
        return 0.0
    weights = bgm.weights_
    means = bgm.means_
    covs = bgm.covariances_
    degrees_of_freedom = bgm.degrees_of_freedom_
    D = n_features
    pxs = []
    cond_means = []
    cond_vars = []
    for k in range(n_components):
        mu = means[k]
        nu_k = degrees_of_freedom[k]
        if nu_k <= D + 1:
            pxs.append(0.0)
            cond_means.append(0.0)
            cond_vars.append(1.0)
            continue
        cov = covs[k] * (nu_k / (nu_k - D - 1))
        mu_y = mu[y_indices]
        mu_x = mu[x_indices]
        cov_yy = cov[np.ix_(y_indices, y_indices)]
        cov_yx = cov[np.ix_(y_indices, x_indices)]
        cov_xy = cov[np.ix_(x_indices, y_indices)]
        cov_xx = cov[np.ix_(x_indices, x_indices)]
        if np.linalg.det(cov_xx) < 1e-8:
            cov_xx += np.eye(cov_xx.shape[0]) * 1e-6
        try:
            inv_cov_xx = np.linalg.inv(cov_xx)
        except np.linalg.LinAlgError:
            warnings.warn(f"Singular cov_xx for component {k}. Skipping component.")
            pxs.append(0.0)
            cond_means.append(0.0)
            cond_vars.append(1.0)
            continue
        mu_cond = mu_y + cov_yx @ inv_cov_xx @ (x_val - mu_x)
        cov_cond = cov_yy - cov_yx @ inv_cov_xx @ cov_xy
        cond_means.append(mu_cond.flatten()[0])
        cond_vars.append(cov_cond.flatten()[0])
        try:
            px = multivariate_normal.pdf(x_val, mean=mu_x, cov=cov_xx)
        except np.linalg.LinAlgError:
            px = 0.0
        pxs.append(px)
    pxs = np.array(pxs)
    if np.sum(pxs) == 0:
        warnings.warn("All marginal densities pxs are zero. Returning density 0.")
        return 0.0
    weights = weights * pxs
    weights = weights / (np.sum(weights) + 1e-10)
    density = 0.0
    for w, m, v in zip(weights, cond_means, cond_vars):
        density += w * norm.pdf(y_val, loc=m, scale=np.sqrt(max(v, 1e-10)))
    return density

def conditional_density_t_marginal(bgm, y_val, x_val, y_idx=0):
    n_components, n_features = bgm.means_.shape
    y_indices = [y_idx]
    x_indices = [i for i in range(n_features) if i != y_idx]
    if len(x_indices) == 0:
        warnings.warn(f"Empty x_indices for y_idx={y_idx}, n_features={n_features}. Returning density 0.")
        return 0.0
    if x_val.shape[0] != len(x_indices):
        warnings.warn(f"x_val shape {x_val.shape} does not match expected {len(x_indices)}. Returning density 0.")
        return 0.0
    weights = bgm.weights_
    means = bgm.means_
    covs = bgm.covariances_
    degrees_of_freedom = bgm.degrees_of_freedom_
    mean_precision = bgm.mean_precision_
    D = n_features
    pxs = []
    cond_densities = []
    for k in range(n_components):
        mu = means[k]
        nu_k = degrees_of_freedom[k]
        beta_k = mean_precision[k]
        if nu_k <= D + 1:
            pxs.append(0.0)
            cond_densities.append(0.0)
            continue
        df_k = nu_k - D + 1
        cov_est = covs[k]  
        W_inv = cov_est * nu_k
        scale_matrix = ((beta_k + 1) / beta_k) * W_inv / (nu_k - D + 1)
        mu_y = mu[y_indices]
        mu_x = mu[x_indices]
        cov_yy = scale_matrix[np.ix_(y_indices, y_indices)]
        cov_yx = scale_matrix[np.ix_(y_indices, x_indices)]
        cov_xy = scale_matrix[np.ix_(x_indices, y_indices)]
        cov_xx = scale_matrix[np.ix_(x_indices, x_indices)]
        if np.linalg.det(cov_xx) < 1e-8:
            cov_xx += np.eye(cov_xx.shape[0]) * 1e-6
        try:
            inv_cov_xx = np.linalg.inv(cov_xx)
        except np.linalg.LinAlgError:
            warnings.warn(f"Singular cov_xx for component {k}. Skipping component.")
            pxs.append(0.0)
            cond_densities.append(0.0)
            continue
        mu_cond = mu_y + cov_yx @ inv_cov_xx @ (x_val - mu_x)
        scale_base = cov_yy - cov_yx @ inv_cov_xx @ cov_xy
        mahala = np.dot((x_val - mu_x), inv_cov_xx @ (x_val - mu_x))
        df_cond = df_k + (D - 1)
        scale_cond = (df_k + mahala) / df_cond * scale_base
        try:
            px = multivariate_t.pdf(x_val, loc=mu_x, shape=cov_xx, df=df_k)
        except Exception:
            px = 0.0
        pxs.append(px)
        try:
            cond_density = t.pdf(y_val, df=df_cond, loc=mu_cond.flatten()[0], scale=np.sqrt(max(scale_cond.flatten()[0], 1e-10)))
        except Exception:
            cond_density = 0.0
        cond_densities.append(cond_density)
    pxs = np.array(pxs)
    if np.sum(pxs) == 0:
        warnings.warn("All marginal densities pxs are zero. Returning density 0.")
        return 0.0
    weights = weights * pxs
    weights = weights / (np.sum(weights) + 1e-10)
    density = 0.0
    for w, cd in zip(weights, cond_densities):
        density += w * cd
    return density



# ---- DENSITY AND DATA GENERATION FUNCTIONS WITH x4 ----

def compute_true_density_complex_x4(row):
    x1, x2, x3, x4, y = row
    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3 + 0.05 * x4)))
    w1 = eta / 3
    w2 = 2 * eta / 3
    w3 = eta
    w4 = 1 - eta

    py1 = stats.norm(x2 + 0.1 * x1 + 0.2 * x4, 0.5).pdf(y)
    py2 = stats.norm(-x2 + 0.1 * x3 - 0.2 * x4, 0.5).pdf(y)
    py3 = stats.norm((x2**2 + 0.5 * x1 * x3 + 0.3 * x4**2) / 100, 0.5).pdf(y)
    py4 = stats.norm(-(x2**2 + 0.5 * x1 * x3 + 0.3 * x4**2) / 100, 0.5).pdf(y)

    py_given_x = w1 * py1 + (w2 - w1) * py2 + (w3 - w2) * py3 + w4 * py4
    return py_given_x

def generate_synthetic_complex_data_x4(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(loc=0, scale=2, size=n_samples)
    x2 = np.array([
        np.random.choice([
            np.random.normal(x1_val**2, 0.5),
            np.random.normal(x1_val, 0.5),
            np.random.normal(-x1_val**2, 0.5)
        ])
        for x1_val in x1
    ])
    mu_x3 = 1 + 0.05 * x1**2 + 0.1 * x2
    x3 = np.random.normal(mu_x3, 1)
    mu_x4 = 2 + 0.1 * x1 - 0.05 * x2 + 0.2 * x3
    x4 = np.random.normal(mu_x4, 1)
    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3 + 0.05 * x4)))
    y = np.array([
        np.random.choice([
            np.random.normal(x2[i] + 0.1 * x1[i] + 0.2 * x4[i], 0.5),
            np.random.normal(-x2[i] + 0.1 * x3[i] - 0.2 * x4[i], 0.5),
            np.random.normal((x2[i]**2 + 0.5 * x1[i] * x3[i] + 0.3 * x4[i]**2) / 100, 0.5),
            np.random.normal(-(x2[i]**2 + 0.5 * x1[i] * x3[i] + 0.3 * x4[i]**2) / 100, 0.5)
        ],
        p=[
            eta[i] / 3,
            (2 * eta[i]) / 3 - eta[i] / 3,
            eta[i] - (2 * eta[i]) / 3,
            1 - eta[i]
        ])
        for i in range(n_samples)
    ])
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


def compute_true_density_gtn1_x4(row):
    x1, x2, x3, x4, y = row
    u1 = 0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2) + 0.3 * x4**2
    u2 = x1 * x2 - 0.5 * x3 + 0.1 * x4
    u3 = np.sin(x1 + x2 + x3 + x4)
    u4 = x1**2 - x2**2 + x3**2 - x4**2
    wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)

    py_given_x = (
        (abs(u1)/wsum_y) * stats.norm(u1, 0.5).pdf(y) +
        (abs(u2)/wsum_y) * stats.norm(u2, 0.5).pdf(y) +
        (abs(u3)/wsum_y) * stats.norm(u3, 0.5).pdf(y) +
        (abs(u4)/wsum_y) * stats.norm(u4, 0.5).pdf(y)
    )
    return py_given_x

def generate_synthetic_gtn1_data_x4(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.25:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.5:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.75:
            x2[i] = np.random.normal(-4, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)
    x3 = np.zeros(n_samples)
    for i in range(n_samples):
        w1 = x1[i]**2
        w2 = x2[i]**2
        w3 = abs(2 * x1[i] * x2[i])
        wsum = w1 + w2 + w3
        u = np.random.uniform()
        if u <= w1/wsum:
            x3[i] = -0.5 * x1[i] + np.random.normal(0, 1)
        elif u <= (w1 + w2)/wsum:
            x3[i] = 0.5 * x2[i] + np.random.normal(0, 1)
        else:
            x3[i] = np.random.normal(0, 1)
    mu_x4 = 1 + 0.2 * x1 - 0.1 * x2 + 0.3 * x3 + 0.05 * x1 * x2 - 0.02 * x2**2 + 0.1 * np.sin(x3)
    x4 = np.random.normal(mu_x4, 1)
    y = np.zeros(n_samples)
    for i in range(n_samples):
        u1 = 0.5 * x3[i] + 0.1 * x1[i]**2 - 0.2 * np.sin(x2[i]) + 0.3 * x4[i]**2
        u2 = x1[i] * x2[i] - 0.5 * x3[i] + 0.1 * x4[i]
        u3 = np.sin(x1[i] + x2[i] + x3[i] + x4[i])
        u4 = x1[i]**2 - x2[i]**2 + x3[i]**2 - x4[i]**2
        wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)
        u = np.random.uniform()
        if u <= abs(u1)/wsum_y:
            y[i] = u1 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2))/wsum_y:
            y[i] = u2 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2) + abs(u3))/wsum_y:
            y[i] = u3 + np.random.normal(0, 0.5)
        else:
            y[i] = u4 + np.random.normal(0, 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})

def compute_true_density_gtn2_x4(row):
    x1, x2, x3, x4, y = row
    mean_y = 0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2) + 0.3 * x4**2
    py_given_x = stats.norm(mean_y, 0.5).pdf(y)
    return py_given_x

def generate_synthetic_gtn2_data_x4(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.2:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.4:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.6:
            x2[i] = np.random.normal(-4, 0.5)
        elif u <= 0.8:
            x2[i] = np.random.normal(0, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)
    x3 = np.zeros(n_samples)
    for i in range(n_samples):
        w1 = x1[i]**2
        w2 = x2[i]**2
        w3 = abs(x1[i])
        w4 = abs(x2[i])
        wsum = w1 + w2 + w3 + w4
        u = np.random.uniform()
        if u <= w1/wsum:
            x3[i] = -0.5 * x1[i]**2 + np.random.normal(0, 1)
        elif u <= (w1 + w2)/wsum:
            x3[i] = 0.5 * x2[i]**2 + np.random.normal(0, 1)
        elif u <= (w1 + w2 + w3)/wsum:
            x3[i] = 0.5 * x1[i] + np.random.normal(0, 1)
        else:
            x3[i] = -0.5 * x2[i] + np.random.normal(0, 1)
    # Mixture structure for x4
    x4 = np.zeros(n_samples)
    for i in range(n_samples):
        v1 = x1[i]**2 + x3[i]**2
        v2 = x2[i]**2 - x3[i]**2
        v3 = x1[i] * x2[i] * x3[i]
        v4 = np.sin(x2[i]) + np.cos(x1[i])
        wsum_x4 = abs(v1) + abs(v2) + abs(v3) + abs(v4)
        u = np.random.uniform()
        if u <= abs(v1)/wsum_x4:
            x4[i] = v1 + np.random.normal(0, 1)
        elif u <= (abs(v1) + abs(v2))/wsum_x4:
            x4[i] = v2 + np.random.normal(0, 1)
        elif u <= (abs(v1) + abs(v2) + abs(v3))/wsum_x4:
            x4[i] = v3 + np.random.normal(0, 1)
        else:
            x4[i] = v4 + np.random.normal(0, 1)
    y = np.random.normal(0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2) + 0.3 * x4**2, 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


#---- DENISTY AND DATA GENERATION FUNCTIONS WITH x3 ----

import numpy as np
import pandas as pd
from scipy import stats


# ---- DENSITY AND DATA GENERATION FUNCTIONS WITH x1-x3 ----

def compute_true_density_complex_x3(row):
    x1, x2, x3, y = row
    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3)))
    w1 = eta / 3
    w2 = 2 * eta / 3
    w3 = eta
    w4 = 1 - eta

    py1 = stats.norm(x2 + 0.1 * x1, 0.5).pdf(y)
    py2 = stats.norm(-x2 + 0.1 * x3, 0.5).pdf(y)
    py3 = stats.norm((x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)
    py4 = stats.norm(-(x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)

    py_given_x = w1 * py1 + (w2 - w1) * py2 + (w3 - w2) * py3 + w4 * py4
    return py_given_x



def generate_synthetic_complex_data_x3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(loc=0, scale=2, size=n_samples)
    x2 = np.array([
        np.random.choice([
            np.random.normal(x1_val**2, 0.5),
            np.random.normal(x1_val, 0.5),
            np.random.normal(-x1_val**2, 0.5)
        ])
        for x1_val in x1
    ])
    mu_x3 = 1 + 0.05 * x1**2 + 0.1 * x2
    x3 = np.random.normal(mu_x3, 1)

    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3)))
    y = np.array([
        np.random.choice([
            np.random.normal(x2[i] + 0.1 * x1[i], 0.5),
            np.random.normal(-x2[i] + 0.1 * x3[i], 0.5),
            np.random.normal((x2[i]**2 + 0.5 * x1[i] * x3[i]) / 100, 0.5),
            np.random.normal(-(x2[i]**2 + 0.5 * x1[i] * x3[i]) / 100, 0.5)
        ],
        p=[
            eta[i] / 3,
            (2 * eta[i]) / 3 - eta[i] / 3,
            eta[i] - (2 * eta[i]) / 3,
            1 - eta[i]
        ])
        for i in range(n_samples)
    ])
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})




def compute_true_density_gtn1_x3(row):
    x1, x2, x3, y = row
    u1 = 0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2)
    u2 = x1 * x2 - 0.5 * x3
    u3 = np.sin(x1 + x2 + x3)
    u4 = x1**2 - x2**2 + x3**2
    wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)

    py_given_x = (
        (abs(u1)/wsum_y) * stats.norm(u1, 0.5).pdf(y) +
        (abs(u2)/wsum_y) * stats.norm(u2, 0.5).pdf(y) +
        (abs(u3)/wsum_y) * stats.norm(u3, 0.5).pdf(y) +
        (abs(u4)/wsum_y) * stats.norm(u4, 0.5).pdf(y)
    )
    return py_given_x

def generate_synthetic_gtn1_data_x3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.25:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.5:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.75:
            x2[i] = np.random.normal(-4, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)
    x3 = np.zeros(n_samples)
    for i in range(n_samples):
        w1 = x1[i]**2
        w2 = x2[i]**2
        w3 = abs(2 * x1[i] * x2[i])
        wsum = w1 + w2 + w3
        u = np.random.uniform()
        if u <= w1/wsum:
            x3[i] = -0.5 * x1[i] + np.random.normal(0, 1)
        elif u <= (w1 + w2)/wsum:
            x3[i] = 0.5 * x2[i] + np.random.normal(0, 1)
        else:
            x3[i] = np.random.normal(0, 1)
    y = np.zeros(n_samples)
    for i in range(n_samples):
        u1 = 0.5 * x3[i] + 0.1 * x1[i]**2 - 0.2 * np.sin(x2[i])
        u2 = x1[i] * x2[i] - 0.5 * x3[i]
        u3 = np.sin(x1[i] + x2[i] + x3[i])
        u4 = x1[i]**2 - x2[i]**2 + x3[i]**2
        wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)
        u = np.random.uniform()
        if u <= abs(u1)/wsum_y:
            y[i] = u1 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2))/wsum_y:
            y[i] = u2 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2) + abs(u3))/wsum_y:
            y[i] = u3 + np.random.normal(0, 0.5)
        else:
            y[i] = u4 + np.random.normal(0, 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

def compute_true_density_gtn2_x3(row):
    x1, x2, x3, y = row
    mean_y = 0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2)
    py_given_x = stats.norm(mean_y, 0.5).pdf(y)
    return py_given_x


def generate_synthetic_gtn2_data_x3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.2:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.4:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.6:
            x2[i] = np.random.normal(-4, 0.5)
        elif u <= 0.8:
            x2[i] = np.random.normal(0, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)
    x3 = np.zeros(n_samples)
    for i in range(n_samples):
        w1 = x1[i]**2
        w2 = x2[i]**2
        w3 = abs(x1[i])
        w4 = abs(x2[i])
        wsum = w1 + w2 + w3 + w4
        u = np.random.uniform()
        if u <= w1/wsum:
            x3[i] = -0.5 * x1[i]**2 + np.random.normal(0, 1)
        elif u <= (w1 + w2)/wsum:
            x3[i] = 0.5 * x2[i]**2 + np.random.normal(0, 1)
        elif u <= (w1 + w2 + w3)/wsum:
            x3[i] = 0.5 * x1[i] + np.random.normal(0, 1)
        else:
            x3[i] = -0.5 * x2[i] + np.random.normal(0, 1)
    y = np.random.normal(0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2), 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})



# ---- DENSITY AND DATA GENERATION FUNCTIONS (no x3) ----

def compute_true_density_complex_nox3(row):
    x1, x2, y = row
    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1)))
    w1 = eta / 3
    w2 = 2 * eta / 3
    w3 = eta
    w4 = 1 - eta

    py1 = stats.norm(x2 + 0.1 * x1, 0.5).pdf(y)
    py2 = stats.norm(-x2, 0.5).pdf(y)
    py3 = stats.norm((x2**2) / 100, 0.5).pdf(y)
    py4 = stats.norm(-(x2**2) / 100, 0.5).pdf(y)

    py_given_x = w1 * py1 + (w2 - w1) * py2 + (w3 - w2) * py3 + w4 * py4
    return py_given_x

def generate_synthetic_complex_data_nox3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(loc=0, scale=2, size=n_samples)
    x2 = np.array([
        np.random.choice([
            np.random.normal(x1_val**2, 0.5),
            np.random.normal(x1_val, 0.5),
            np.random.normal(-x1_val**2, 0.5)
        ])
        for x1_val in x1
    ])
    eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1)))
    y = np.array([
        np.random.choice([
            np.random.normal(x2[i] + 0.1 * x1[i], 0.5),
            np.random.normal(-x2[i], 0.5),
            np.random.normal((x2[i]**2) / 100, 0.5),
            np.random.normal(-(x2[i]**2) / 100, 0.5)
        ],
        p=[
            eta[i] / 3,
            (2 * eta[i]) / 3 - eta[i] / 3,
            eta[i] - (2 * eta[i]) / 3,
            1 - eta[i]
        ])
        for i in range(n_samples)
    ])
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})

def compute_true_density_gtn1_nox3(row):
    x1, x2, y = row
    u1 = 0.3 * x1 + 0.2 * x2
    u2 = 0.5 * x1 - 0.3 * x2**2
    u3 = np.sin(x1) + 0.1 * x2**3
    u4 = 0.2 * x1**2 - 0.1 * x2

    wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)

    py_given_x = (
        (abs(u1)/wsum_y) * stats.norm(u1, 0.5).pdf(y) +
        (abs(u2)/wsum_y) * stats.norm(u2, 0.5).pdf(y) +
        (abs(u3)/wsum_y) * stats.norm(u3, 0.5).pdf(y) +
        (abs(u4)/wsum_y) * stats.norm(u4, 0.5).pdf(y)
    )
    return py_given_x

def generate_synthetic_gtn1_data_nox3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.25:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.5:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.75:
            x2[i] = np.random.normal(-4, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)

    y = np.zeros(n_samples)
    for i in range(n_samples):
        # Nonlinear mixture components
        u1 = 0.3 * x1[i] + 0.2 * x2[i]
        u2 = 0.5 * x1[i] - 0.3 * x2[i]**2
        u3 = np.sin(x1[i]) + 0.1 * x2[i]**3
        u4 = 0.2 * x1[i]**2 - 0.1 * x2[i]

        wsum_y = abs(u1) + abs(u2) + abs(u3) + abs(u4)
        u = np.random.uniform()
        if u <= abs(u1)/wsum_y:
            y[i] = u1 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2))/wsum_y:
            y[i] = u2 + np.random.normal(0, 0.5)
        elif u <= (abs(u1) + abs(u2) + abs(u3))/wsum_y:
            y[i] = u3 + np.random.normal(0, 0.5)
        else:
            y[i] = u4 + np.random.normal(0, 0.5)

    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})

def compute_true_density_gtn2_nox3(row):
    x1, x2, y = row
    mean_y = 0.1 * x1**2 - 0.2 * np.sin(x2)
    py_given_x = stats.norm(mean_y, 0.5).pdf(y)
    return py_given_x

def generate_synthetic_gtn2_data_nox3(n_samples, seed=0):
    np.random.seed(seed)
    x1 = np.random.normal(0, 3, size=n_samples)
    x2 = np.zeros(n_samples)
    for i in range(n_samples):
        u = np.random.uniform()
        if u <= 0.2:
            x2[i] = np.random.normal(-8, 1)
        elif u <= 0.4:
            x2[i] = np.random.normal(8, 1)
        elif u <= 0.6:
            x2[i] = np.random.normal(-4, 0.5)
        elif u <= 0.8:
            x2[i] = np.random.normal(0, 0.5)
        else:
            x2[i] = np.random.normal(4, 0.5)
    y = np.random.normal(0.1 * x1**2 - 0.2 * np.sin(x2), 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})

# ---- Define all density setups ----
'''
densities = [
    # --- nox3 case ---
    {
        "name": "complex_nox3",
        "gen_func": generate_synthetic_complex_data_nox3,
        "dens_func": compute_true_density_complex_nox3,
        "expected_columns": ["x1", "x2", "y"],
        "evidence": ["x1", "x2"],
        "csv": "resultados/mae_summary_ckde_bgm_complex_nox3_15000train_500val_10.csv"
    },
    {
        "name": "gtn1_nox3",
        "gen_func": generate_synthetic_gtn1_data_nox3,
        "dens_func": compute_true_density_gtn1_nox3,
        "expected_columns": ["x1", "x2", "y"],
        "evidence": ["x1", "x2"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn1_nox3_15000train_500val_10.csv"
    },
    {
        "name": "gtn2_nox3",
        "gen_func": generate_synthetic_gtn2_data_nox3,
        "dens_func": compute_true_density_gtn2_nox3,
        "expected_columns": ["x1", "x2", "y"],
        "evidence": ["x1", "x2"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn2_nox3_15000train_500val_10.csv"
    }
]
'''


# --- x3 case ---

densities = [
    {
        "name": "complex_x3",
        "gen_func": generate_synthetic_complex_data_x3,
        "dens_func": compute_true_density_complex_x3,
        "expected_columns": ["x1", "x2", "x3", "y"],
        "evidence": ["x1", "x2", "x3"],
        "csv": "resultados/mae_summary_ckde_bgm_complex_x3_15000train_500val_10.csv"
    },
    {
        "name": "gtn1_x3",
        "gen_func": generate_synthetic_gtn1_data_x3,
        "dens_func": compute_true_density_gtn1_x3,
        "expected_columns": ["x1", "x2", "x3", "y"],
        "evidence": ["x1", "x2", "x3"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn1_x3_15000train_500val_10.csv"
    },
    {
        "name": "gtn2_x3",
        "gen_func": generate_synthetic_gtn2_data_x3,
        "dens_func": compute_true_density_gtn2_x3,
        "expected_columns": ["x1", "x2", "x3", "y"],
        "evidence": ["x1", "x2", "x3"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn2_x3_15000train_500val_10.csv"
    }
]

'''   
# --- x4 case ---
densities = [    
    {
        "name": "complex_x4",
        "gen_func": generate_synthetic_complex_data_x4,
        "dens_func": compute_true_density_complex_x4,
        "expected_columns": ["x1", "x2", "x3", "x4", "y"],
        "evidence": ["x1", "x2", "x3", "x4"],
        "csv": "resultados/mae_summary_ckde_bgm_complex_x4_15000train_500val_10.csv"
    },
    {
        "name": "gtn1_x4",
        "gen_func": generate_synthetic_gtn1_data_x4,
        "dens_func": compute_true_density_gtn1_x4,
        "expected_columns": ["x1", "x2", "x3", "x4", "y"],
        "evidence": ["x1", "x2", "x3", "x4"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn1_x4_15000train_500val_10.csv"
    },
    {
        "name": "gtn2_x4",
        "gen_func": generate_synthetic_gtn2_data_x4,
        "dens_func": compute_true_density_gtn2_x4,
        "expected_columns": ["x1", "x2", "x3", "x4", "y"],
        "evidence": ["x1", "x2", "x3", "x4"],
        "csv": "resultados/mae_summary_ckde_bgm_gtn2_x4_15000train_500val_10.csv"
    }
]
'''
# ---- Experiment Loop ----

for density in densities:
    results = []
    print(f"\n=== Running experiments for {density['name']} ===")
    for i in range(1, 21):
        try:
            df = density["gen_func"](15000, seed=i)
            result_df = density["gen_func"](500, seed=i + 200000)

            # Validate data
            if not all(col in result_df.columns for col in density["expected_columns"]):
                raise ValueError(f"result_df missing columns: {set(density['expected_columns']) - set(result_df.columns)}")

            # ---- CKDE with UCV ----
            t0 = time.time()
            ckde_ucv = pb.CKDE(variable='y', evidence=density["evidence"], bandwidth_selector=pb.UCV())
            ckde_ucv.fit(df)
            ckde_ucv_train_time = time.time() - t0
            t0 = time.time()
            f_hat_kde_ucv = np.exp(ckde_ucv.logl(result_df))
            ckde_ucv_pred_time = time.time() - t0

            # ---- CKDE with default bandwidth ----
            t0 = time.time()
            ckde_normal = pb.CKDE(variable='y', evidence=density["evidence"])
            ckde_normal.fit(df)
            ckde_normal_train_time = time.time() - t0
            t0 = time.time()
            f_hat_kde_normal = np.exp(ckde_normal.logl(result_df))
            ckde_normal_pred_time = time.time() - t0

            # ---- BGM ----
            t0 = time.time()
            bgm = BayesianGaussianMixture(n_components=10, covariance_type='full', max_iter=2000, random_state=42)
            bgm.fit(df[["y"] + density["evidence"]])
            bgm_train_time = time.time() - t0

            # BGM predictions (original, NW, t-marginal)
            t0 = time.time()
            f_hat_bgm = np.array([
                conditional_density_for_row(
                    bgm,
                    row["y"],
                    row[density["evidence"]].values.flatten(),
                    y_idx=0
                ) for idx, row in result_df.iterrows()
            ])
            bgm_pred_time = time.time() - t0

            t0 = time.time()
            f_hat_bgm_nw = np.array([
                conditional_density_nw_expected(
                    bgm,
                    row["y"],
                    row[density["evidence"]].values.flatten(),
                    y_idx=0
                ) for idx, row in result_df.iterrows()
            ])
            bgm_nw_pred_time = time.time() - t0

            t0 = time.time()
            f_hat_bgm_t = np.array([
                conditional_density_t_marginal(
                    bgm,
                    row["y"],
                    row[density["evidence"]].values.flatten(),
                    y_idx=0
                ) for idx, row in result_df.iterrows()
            ])
            bgm_t_pred_time = time.time() - t0
            print(f_hat_bgm_t)
            # ---- Compute true density ----
            f_true = result_df.apply(density["dens_func"], axis=1)
            print(f_true)
            # ---- Store results (example: MAE) ----
            mae_ckde_ucv = np.mean(np.abs(f_hat_kde_ucv - f_true))
            mae_ckde_normal = np.mean(np.abs(f_hat_kde_normal - f_true))
            mae_bgm = np.mean(np.abs(f_hat_bgm - f_true))
            mae_bgm_nw = np.mean(np.abs(f_hat_bgm_nw - f_true))
            mae_bgm_t = np.mean(np.abs(f_hat_bgm_t - f_true))

            results.append({
                "rep": i,
                "ckde_ucv_mae": mae_ckde_ucv,
                "ckde_normal_mae": mae_ckde_normal,
                "bgm_mae": mae_bgm,
                "bgm_nw_mae": mae_bgm_nw,
                "bgm_t_mae": mae_bgm_t,
                "ckde_ucv_train_time": ckde_ucv_train_time,
                "ckde_ucv_pred_time": ckde_ucv_pred_time,
                "ckde_normal_train_time": ckde_normal_train_time,
                "ckde_normal_pred_time": ckde_normal_pred_time,
                "bgm_train_time": bgm_train_time,
                "bgm_pred_time": bgm_pred_time,
                "bgm_nw_pred_time": bgm_nw_pred_time,
                "bgm_t_pred_time": bgm_t_pred_time
            })
            print(
                f"i={i} | MAE (CKDE_UCV): {mae_ckde_ucv:.6f} | MAE (CKDE_NORMAL): {mae_ckde_normal:.6f} | "
                f"MAE (BGM): {mae_bgm:.6f} | MAE (BGM_NW): {mae_bgm_nw:.6f} | MAE (BGM_T): {mae_bgm_t:.6f} | "
                f"CKDE_UCV train: {ckde_ucv_train_time:.2f}s, pred: {ckde_ucv_pred_time:.2f}s | "
                f"CKDE_NORMAL train: {ckde_normal_train_time:.2f}s, pred: {ckde_normal_pred_time:.2f}s | "
                f"BGM train: {bgm_train_time:.2f}s, pred: {bgm_pred_time:.2f}s | "
                f"BGM_NW pred: {bgm_nw_pred_time:.2f}s | BGM_T pred: {bgm_t_pred_time:.2f}s"
            )
        except Exception as e:
            print(f"Error in {density['name']} rep {i}: {e}")

    # ---- Save results ----
    results_df = pd.DataFrame(results)
    results_df.to_csv(density["csv"], index=False)
    print(f"Saved results to {density['csv']}")
