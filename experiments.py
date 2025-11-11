import pandas as pd
import numpy as np
import time
from scipy import stats
from scipy.stats import multivariate_normal, norm, multivariate_t, t
from sklearn.mixture import BayesianGaussianMixture
import pybnesian as pb
import warnings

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
        W_inv = cov_est * (nu_k - D - 1)
        scale_matrix = ((beta_k + 1) / beta_k) * W_inv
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

# ---- Density and Data Generation Functions ----

def compute_true_density_complex(row):
    x1, x2, x3, y = row
    px1 = stats.norm(0, 2).pdf(x1)
    px2_given_x1 = (
        1/3 * stats.norm(x1**2, 0.5).pdf(x2) +
        1/3 * stats.norm(x1, 0.5).pdf(x2) +
        1/3 * stats.norm(-x1**2, 0.5).pdf(x2)
    )
    mu_x3 = 1 + 0.05 * x1**2 + 0.1 * x2
    px3_given_x12 = stats.norm(mu_x3, 1).pdf(x3)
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
    return px1 * px2_given_x1 * px3_given_x12 * py_given_x

def generate_synthetic_complex_data(n_samples, seed=0):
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

def compute_true_density_gtn1(row):
    x1, x2, x3, y = row
    px1 = stats.norm(0, 3).pdf(x1)
    px2 = (
        0.25 * stats.norm(-8, 1).pdf(x2) +
        0.25 * stats.norm(8, 1).pdf(x2) +
        0.25 * stats.norm(-4, 0.5).pdf(x2) +
        0.25 * stats.norm(4, 0.5).pdf(x2)
    )
    w1 = x1**2
    w2 = x2**2
    w3 = abs(2 * x1 * x2)
    wsum = w1 + w2 + w3
    px3 = (
        (w1/wsum) * stats.norm(-0.5 * x1, 1).pdf(x3) +
        (w2/wsum) * stats.norm(0.5 * x2, 1).pdf(x3) +
        (w3/wsum) * stats.norm(0, 1).pdf(x3)
    )
    py = stats.norm(0.3 * x1 + 0.2 * x2 + 0.5 * x3, 0.5).pdf(y)
    return px1 * px2 * px3 * py

def generate_synthetic_gtn1_data(n_samples, seed=0):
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
    y = np.random.normal(0.3 * x1 + 0.2 * x2 + 0.5 * x3, 0.5)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

def compute_true_density_gtn2(row):
    x1, x2, x3, y = row
    px1 = stats.norm(0, 3).pdf(x1)
    px2 = (
        0.2 * stats.norm(-8, 1).pdf(x2) +
        0.2 * stats.norm(8, 1).pdf(x2) +
        0.2 * stats.norm(-4, 0.5).pdf(x2) +
        0.2 * stats.norm(0, 0.5).pdf(x2) +
        0.2 * stats.norm(4, 0.5).pdf(x2)
    )
    w1 = x1**2
    w2 = x2**2
    w3 = abs(x1)
    w4 = abs(x2)
    wsum = w1 + w2 + w3 + w4
    px3 = (
        (w1/wsum) * stats.norm(-0.5 * x1**2, 1).pdf(x3) +
        (w2/wsum) * stats.norm(0.5 * x2**2, 1).pdf(x3) +
        (w3/wsum) * stats.norm(0.5 * x1, 1).pdf(x3) +
        (w4/wsum) * stats.norm(-0.5 * x2, 1).pdf(x3)
    )
    mean_y = 0.5 * x3 + 0.1 * x1**2 - 0.2 * np.sin(x2)
    py = stats.norm(mean_y, 0.5).pdf(y)
    return px1 * px2 * px3 * py

def generate_synthetic_gtn2_data(n_samples, seed=0):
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

# ---- Experiment Loop ----

densities = [
    {
        "name": "complex",
        "gen_func": generate_synthetic_complex_data,
        "dens_func": compute_true_density_complex,
        "csv": "resultados/mae_summary_ckde_bgm_complex_30000train_500val_15.csv"
    },
    {
        "name": "gtn1",
        "gen_func": generate_synthetic_gtn1_data,
        "dens_func": compute_true_density_gtn1,
        "csv": "resultados/mae_summary_ckde_bgm_gtn1_30000train_500val_15.csv"
    },
    {
        "name": "gtn2",
        "gen_func": generate_synthetic_gtn2_data,
        "dens_func": compute_true_density_gtn2,
        "csv": "resultados/mae_summary_ckde_bgm_gtn2_30000train_500val_15.csv"
    }
]

for density in densities:
    results = []
    print(f"\n=== Running experiments for {density['name']} ===")
    for i in range(1, 21):
        try:
            df = density["gen_func"](30000, seed=i)
            result_df = density["gen_func"](500, seed=i + 200000)

            # Validate data
            expected_columns = ["x1", "x2", "x3", "y"]
            if not all(col in result_df.columns for col in expected_columns):
                raise ValueError(f"result_df missing columns: {set(expected_columns) - set(result_df.columns)}")

            # CKDE with UCV
            t0 = time.time()
            ckde_ucv = pb.CKDE(variable='y', evidence=['x1', 'x2', 'x3'], bandwidth_selector=pb.UCV())
            ckde_ucv.fit(df)
            ckde_ucv_train_time = time.time() - t0
            t0 = time.time()
            f_hat_kde_ucv = np.exp(ckde_ucv.logl(result_df))
            ckde_ucv_pred_time = time.time() - t0

            # CKDE with default bandwidth
            t0 = time.time()
            ckde_normal = pb.CKDE(variable='y', evidence=['x1', 'x2', 'x3'])
            ckde_normal.fit(df)
            ckde_normal_train_time = time.time() - t0
            t0 = time.time()
            f_hat_kde_normal = np.exp(ckde_normal.logl(result_df))
            ckde_normal_pred_time = time.time() - t0

            # BGM with original, NW-expected, and t-marginal densities
            t0 = time.time()
            try:
                bgm = BayesianGaussianMixture(n_components=15, covariance_type='full', max_iter=2000, random_state=42)
                bgm.fit(df[["y", "x1", "x2", "x3"]])
                bgm_train_time = time.time() - t0

                # Validate BGM attributes
                if bgm.means_.shape[1] != 4:
                    raise ValueError(f"Unexpected bgm.means_ shape: {bgm.means_.shape}")
                if bgm.covariances_.shape[1:] != (4, 4):
                    raise ValueError(f"Unexpected bgm.covariances_ shape: {bgm.covariances_.shape}")
                if len(bgm.degrees_of_freedom_) != bgm.n_components:
                    raise ValueError(f"Unexpected bgm.degrees_of_freedom_ shape: {len(bgm.degrees_of_freedom_)}")
                if len(bgm.mean_precision_) != bgm.n_components:
                    raise ValueError(f"Unexpected bgm.mean_precision_ shape: {len(bgm.mean_precision_)}")

                # Original BGM density
                t0 = time.time()
                f_hat_bgm = np.array([
                    conditional_density_for_row(
                        bgm,
                        row["y"],
                        row[["x1", "x2", "x3"]].values.flatten(),
                        y_idx=0
                    ) for idx, row in result_df.iterrows()
                ])
                bgm_pred_time = time.time() - t0

                # BGM with Normal-Wishart expected covariance
                t0 = time.time()
                f_hat_bgm_nw = np.array([
                    conditional_density_nw_expected(
                        bgm,
                        row["y"],
                        row[["x1", "x2", "x3"]].values.flatten(),
                        y_idx=0
                    ) for idx, row in result_df.iterrows()
                ])
                bgm_nw_pred_time = time.time() - t0

                # BGM with marginal t-distribution
                t0 = time.time()
                f_hat_bgm_t = np.array([
                    conditional_density_t_marginal(
                        bgm,
                        row["y"],
                        row[["x1", "x2", "x3"]].values.flatten(),
                        y_idx=0
                    ) for idx, row in result_df.iterrows()
                ])
                bgm_t_pred_time = time.time() - t0
            except Exception as bgm_err:
                print(f"Error fitting/predicting with BGM on i={i}: {bgm_err}")
                bgm_train_time = np.nan
                bgm_pred_time = np.nan
                bgm_nw_pred_time = np.nan
                bgm_t_pred_time = np.nan
                f_hat_bgm = np.full(len(result_df), np.nan)
                f_hat_bgm_nw = np.full(len(result_df), np.nan)
                f_hat_bgm_t = np.full(len(result_df), np.nan)

            # True density
            true_densities = result_df.apply(density["dens_func"], axis=1).values

            # MAEs
            print(f_hat_bgm_t)
            print(true_densities)
            mae_kde_ucv = np.mean(np.abs(f_hat_kde_ucv - true_densities))
            mae_kde_normal = np.mean(np.abs(f_hat_kde_normal - true_densities))
            mae_bgm = np.nanmean(np.abs(f_hat_bgm - true_densities))
            mae_bgm_nw = np.nanmean(np.abs(f_hat_bgm_nw - true_densities))
            mae_bgm_t = np.nanmean(np.abs(f_hat_bgm_t - true_densities))

            print(
                f"i={i} | MAE (CKDE_UCV): {mae_kde_ucv:.6f} | MAE (CKDE_NORMAL): {mae_kde_normal:.6f} | "
                f"MAE (BGM): {mae_bgm:.6f} | MAE (BGM_NW): {mae_bgm_nw:.6f} | MAE (BGM_T): {mae_bgm_t:.6f} | "
                f"CKDE_UCV train: {ckde_ucv_train_time:.2f}s, pred: {ckde_ucv_pred_time:.2f}s | "
                f"CKDE_NORMAL train: {ckde_normal_train_time:.2f}s, pred: {ckde_normal_pred_time:.2f}s | "
                f"BGM train: {bgm_train_time:.2f}s, pred: {bgm_pred_time:.2f}s | "
                f"BGM_NW pred: {bgm_nw_pred_time:.2f}s | BGM_T pred: {bgm_t_pred_time:.2f}s"
            )

            results.append({
                "i": i,
                "MAE_CKDE_UCV": mae_kde_ucv,
                "CKDE_UCV_train_time": ckde_ucv_train_time,
                "CKDE_UCV_pred_time": ckde_ucv_pred_time,
                "MAE_CKDE_NORMAL": mae_kde_normal,
                "CKDE_NORMAL_train_time": ckde_normal_train_time,
                "CKDE_NORMAL_pred_time": ckde_normal_pred_time,
                "MAE_BGM": mae_bgm,
                "BGM_train_time": bgm_train_time,
                "BGM_pred_time": bgm_pred_time,
                "MAE_BGM_NW": mae_bgm_nw,
                "BGM_NW_pred_time": bgm_nw_pred_time,
                "MAE_BGM_T": mae_bgm_t,
                "BGM_T_pred_time": bgm_t_pred_time
            })

        except Exception as e:
            print(f"Skipping i={i} for {density['name']} due to error: {e}")

    mae_df = pd.DataFrame(results)
    mae_df.to_csv(density["csv"], index=False)
    print(f"Results for {density['name']} saved to {density['csv']}")
    print(mae_df)