"""
Bayesian Network Models for Continuous Data Density Estimation.

This module provides implementations for four distinct Bayesian Network (BN) 
approaches tailored for continuous variables:
1. SemiparametricBN: Mixed linear (OLS) and non-linear (Kernel Regression) parents.
2. GaussianCBN: Multivariate Gaussian Copula Bayesian Network.
3. GPCBN: Gaussian Pair-Copula Bayesian Network.
4. SubaggedUCV: A Subsample Aggregating wrapper for Unbiased Cross-Validation for Semiparametric Bayesian Networks.

Dependencies: numpy, pandas, scipy, networkx, pybnesian
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
import networkx as nx

# Conditional import for pybnesian to prevent crashes if used in environments without it
try:
    import pybnesian as pb
except ImportError:
    pb = None
    print("Warning: 'pybnesian' is not installed. SubaggedUCV will not function properly.")


# ==============================================================================
# SHARED UTILITIES & HELPER CLASSES
# ==============================================================================

def create_ecdf_interpolator(x: np.ndarray) -> interp1d:
    """
    Creates an interpolated Empirical Cumulative Distribution Function (ECDF) 
    for continuous mapping to the uniform domain [0, 1].
    
    This avoids exactly 0 or 1 to prevent infinities during probit transformations.
    
    Args:
        x (np.ndarray): 1D array of continuous observations.
        
    Returns:
        interp1d: A callable linear interpolator function.
    """
    x_sorted = np.sort(x)
    # Empirical ranks adjusted to strictly avoid 0.0 and 1.0
    u = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    return interp1d(x_sorted, u, kind='linear', bounds_error=False, fill_value=(u[0], u[-1]))


class NadarayaWatson:
    """
    Nadaraya-Watson Kernel Regression Estimator (Memory-Optimized).
    
    Used primarily for estimating non-linear conditional expectations in the 
    Semiparametric Bayesian Network.
    """
    def __init__(self, bandwidth=None):
        self.bandwidth = bandwidth
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fits the estimator and calculates Silverman's bandwidth if none is provided."""
        self.X_train = np.atleast_2d(X)
        self.y_train = np.asarray(y)
        
        if self.bandwidth is None:
            n, d = self.X_train.shape
            sigma = np.std(self.X_train, axis=0).mean()
            if sigma == 0: 
                sigma = 1.0
            self.bandwidth = sigma * (4 / (d + 2))**(1 / (d + 4)) * (n ** (-1 / (d + 4)))
            
    def predict(self, X: np.ndarray, batch_size: int = 2000) -> np.ndarray:
        """
        Predicts target values for X using distance-based kernel weighting.
        Processes data in batches to prevent Out-Of-Memory (OOM) errors on large N.
        """
        X_test = np.atleast_2d(X)
        n_test = X_test.shape[0]
        preds = np.zeros(n_test)
        
        for i in range(0, n_test, batch_size):
            X_batch = X_test[i:i + batch_size]
            
            # Squared Euclidean distance matrix (batch_size x N_train)
            sq_dists = cdist(X_batch, self.X_train, metric='sqeuclidean')
            weights = np.exp(-0.5 * sq_dists / (self.bandwidth ** 2))
            
            # Row-wise sum for normalization, avoiding division by zero
            weight_sums = weights.sum(axis=1, keepdims=True)
            weight_sums[weight_sums == 0] = 1e-10
            
            preds[i:i + batch_size] = (weights @ self.y_train) / weight_sums.flatten()
            
        return preds


# ==============================================================================
# BAYESIAN NETWORK MODELS
# ==============================================================================

class SemiparametricBN:
    """
    Semiparametric Bayesian Network (SBN) for continuous data.
    
    Dynamically splits parent variables into linear and non-linear subsets based 
    on statistical significance testing.
    - Linear relationships are modeled via Ordinary Least Squares (OLS).
    - Non-linear relationships are modeled via Nadaraya-Watson kernel regression.
    - Mixed relationships use Robinson's partial linear approach.
    """
    def __init__(self, dag: nx.DiGraph, alpha: float = 0.05):
        """
        Args:
            dag (nx.DiGraph): The known directed acyclic graph structure.
            alpha (float): P-value significance threshold for linearity testing.
        """
        self.dag = dag
        self.nodes = list(nx.topological_sort(dag))
        self.parents = {n: list(dag.predecessors(n)) for n in self.nodes}
        self.alpha = alpha
        self.cpds = {}

    def _test_linearity(self, X: np.ndarray, y: np.ndarray) -> list:
        """Evaluates linear significance of parents using standard OLS p-values."""
        n, k = X.shape
        if k == 0: return []
        
        X_test = np.column_stack((np.ones(n), X)) # Add intercept
        
        # OLS estimation
        inv_XtX = np.linalg.pinv(X_test.T @ X_test)
        beta = inv_XtX @ X_test.T @ y
        preds = X_test @ beta
        
        # Statistical testing
        sse = np.sum((y - preds)**2)
        mse = sse / max(1, (n - k - 1))
        se_beta = np.sqrt(np.diag(inv_XtX) * mse)
        se_beta[se_beta == 0] = 1e-10
        
        t_stats = beta / se_beta
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=max(1, n - k - 1)))
        
        # Mask where p-value < alpha (ignore intercept at index 0)
        return p_values[1:] < self.alpha

    def fit(self, data: pd.DataFrame):
        """Fits the semiparametric conditional models for each node."""
        df = data[self.nodes].copy()
        
        for node in self.nodes:
            pa = self.parents[node]
            y = df[node].values
            
            # Case 1: No parents (Marginal Gaussian)
            if not pa:
                self.cpds[node] = {'type': 'marginal', 'mean': np.mean(y), 'var': np.var(y)}
                continue
                
            X_pa = df[pa].values
            
            # Test linearity to partition parents into Linear (J1) and Non-linear (J2)
            is_linear = self._test_linearity(X_pa, y)
            J1 = [pa[idx] for idx, lin in enumerate(is_linear) if lin]
            J2 = [pa[idx] for idx, lin in enumerate(is_linear) if not lin]
            
            cpd = {'type': 'semiparametric', 'J1': J1, 'J2': J2}
            
            # Case 2: Fully Linear Model
            if len(J2) == 0:
                X_J1 = df[J1].values
                beta, _, _, _ = np.linalg.lstsq(X_J1, y, rcond=None)
                preds = X_J1 @ beta
                cpd['beta'], cpd['var'] = beta, np.var(y - preds)
                
            # Case 3: Fully Non-linear Model
            elif len(J1) == 0:
                X_J2 = df[J2].values
                nw = NadarayaWatson()
                nw.fit(X_J2, y)
                preds = nw.predict(X_J2)
                cpd['R'], cpd['var'] = nw, np.var(y - preds)
                
            # Case 4: Partially Linear Model (Robinson's Approach)
            else:
                X_J1, X_J2 = df[J1].values, df[J2].values
                
                # Estimate E(Y | J2)
                nw_y = NadarayaWatson()
                nw_y.fit(X_J2, y)
                y_hat_J2 = nw_y.predict(X_J2)
                
                # Estimate E(J1 | J2)
                X_J1_hat_J2 = np.zeros_like(X_J1)
                for col in range(X_J1.shape[1]):
                    nw_x = NadarayaWatson()
                    nw_x.fit(X_J2, X_J1[:, col])
                    X_J1_hat_J2[:, col] = nw_x.predict(X_J2)
                
                # Regress residuals to isolate linear parameters (beta)
                beta, _, _, _ = np.linalg.lstsq(X_J1 - X_J1_hat_J2, y - y_hat_J2, rcond=None)
                cpd['beta'] = beta
                
                # Estimate final non-linear function R(J2) on the remaining signal
                nw_R = NadarayaWatson()
                nw_R.fit(X_J2, y - (X_J1 @ beta))
                cpd['R'] = nw_R
                
                # Calculate variance
                preds = (X_J1 @ beta) + nw_R.predict(X_J2)
                cpd['var'] = np.var(y - preds)
                
            # Numerical stability guard
            cpd['var'] = max(cpd['var'], 1e-6)
            self.cpds[node] = cpd

    def log_density(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluates the Joint Probability Density (JPD) in log space."""
        df = data[self.nodes].copy()
        log_pdf = np.zeros(len(df))
        
        for node in self.nodes:
            cpd = self.cpds[node]
            y = df[node].values
            
            if cpd['type'] == 'marginal':
                log_pdf += stats.norm.logpdf(y, loc=cpd['mean'], scale=np.sqrt(cpd['var']))
                continue
                
            J1, J2 = cpd['J1'], cpd['J2']
            preds = np.zeros(len(df))
            
            if len(J1) > 0: preds += df[J1].values @ cpd['beta']
            if len(J2) > 0: preds += cpd['R'].predict(df[J2].values)
                
            log_pdf += stats.norm.logpdf(y, loc=preds, scale=np.sqrt(cpd['var']))
            
        return log_pdf


class GaussianCBN:
    """
    Gaussian Copula Bayesian Network (CBN).
    
    Decouples the estimation of marginals (via Kernel Density Estimation) from 
    the dependence structure (multivariate Gaussian local copulas).
    """
    def __init__(self, dag: nx.DiGraph):
        self.dag = dag
        self.nodes = list(nx.topological_sort(dag))
        self.parents = {n: list(dag.predecessors(n)) for n in self.nodes}
        
        self.kdes = {}
        self.ecdfs = {}
        self.local_models = {}

    def fit(self, data: pd.DataFrame):
        """Fits the decoupled marginals and Z-space linear regression models."""
        df = data[self.nodes].copy()
        Z_df = pd.DataFrame(index=df.index, columns=df.columns)
        
        # 1. Estimate continuous marginals and transform to normal space
        for col in self.nodes:
            x = df[col].values
            self.kdes[col] = stats.gaussian_kde(x)
            self.ecdfs[col] = create_ecdf_interpolator(x)
            
            u = np.clip(self.ecdfs[col](x), 1e-6, 1 - 1e-6)
            Z_df[col] = stats.norm.ppf(u)
            
        # 2. Estimate multivariate Gaussian copulas via linear regression
        for node in self.nodes:
            pa = self.parents[node]
            if not pa: continue
            
            y_train = Z_df[node].values
            X_train = Z_df[pa].values
            
            # Regression weights capture the conditional correlation structure
            weights, _, _, _ = np.linalg.lstsq(X_train, y_train, rcond=None)
            residuals = y_train - (X_train @ weights)
            
            self.local_models[node] = {
                'weights': weights,
                'cond_variance': np.var(residuals)
            }

    def log_density(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluates JPD as the sum of log marginals and log copula quotients."""
        df = data[self.nodes].copy()
        log_pdf = np.zeros(len(df))
        Z_df = pd.DataFrame(index=df.index, columns=df.columns)
        
        # 1. Marginal Densities
        for col in self.nodes:
            x = df[col].values
            pdf_vals = self.kdes[col](x)
            log_pdf += np.log(np.maximum(pdf_vals, 1e-10))
            
            u = np.clip(self.ecdfs[col](x), 1e-6, 1 - 1e-6)
            Z_df[col] = stats.norm.ppf(u)
            
        # 2. Copula Quotient Terms (R_c)
        for node in self.nodes:
            pa = self.parents[node]
            if not pa: continue
                
            z_x = Z_df[node].values
            z_pa = Z_df[pa].values
            
            weights = self.local_models[node]['weights']
            cond_var = self.local_models[node]['cond_variance']
            
            # Evaluate Gaussian copula quotient: log( phi(z_x | z_pa) / phi(z_x) )
            cond_mean = z_pa @ weights
            log_phi_cond = stats.norm.logpdf(z_x, loc=cond_mean, scale=np.sqrt(cond_var))
            log_phi_marg = stats.norm.logpdf(z_x, loc=0, scale=1)
            
            log_pdf += (log_phi_cond - log_phi_marg)
            
        return log_pdf


class GPCBN:
    """
    Gaussian Pair-Copula Bayesian Network.
    
    Models the joint distribution by breaking down the dependence structure into 
    cascading conditional bivariate Gaussian pair-copulas.
    """
    def __init__(self, dag: nx.DiGraph):
        self.dag = dag
        self.nodes = list(nx.topological_sort(dag))
        # Alphabetical sorting of parents is maintained for pair-copula determinism
        self.parents = {n: sorted(list(dag.predecessors(n))) for n in self.nodes}
        
        self.kdes = {}
        self.ecdfs = {}
        self.copula_params = {}

    def fit(self, data: pd.DataFrame):
        """Fits marginals, applies h-functions, and derives conditional correlations."""
        df = data[self.nodes].copy()
        Z_df = pd.DataFrame(index=df.index, columns=df.columns)
        
        # 1. Marginals and Normal Space Transformation
        for col in self.nodes:
            x = df[col].values
            self.kdes[col] = stats.gaussian_kde(x)
            self.ecdfs[col] = create_ecdf_interpolator(x)
            
            u = np.clip(self.ecdfs[col](x), 1e-6, 1 - 1e-6)
            Z_df[col] = stats.norm.ppf(u)
            
        # 2. Pair-Copula Conditional Correlations
        for node in self.nodes:
            pa = self.parents[node]
            self.copula_params[node] = []
            z_X_curr = Z_df[node].values.copy()
            
            for j, p in enumerate(pa):
                # Isolate Z_{P_j | P_{0:j-1}}
                if j == 0:
                    z_P_curr = Z_df[p].values
                    weights, std_err = [], 1.0
                else:
                    X_train = Z_df[pa[:j]].values
                    y_train = Z_df[p].values
                    weights, _, _, _ = np.linalg.lstsq(X_train, y_train, rcond=None)
                    residuals = y_train - (X_train @ weights)
                    std_err = np.std(residuals)
                    z_P_curr = residuals / std_err
                
                # Compute conditional correlation for the pair
                rho = np.clip(np.corrcoef(z_X_curr, z_P_curr)[0, 1], -0.999, 0.999)
                
                self.copula_params[node].append({
                    'parent': p, 'rho': rho, 'weights': weights, 'std_err': std_err
                })
                
                # Apply the h-function to condition the target node for the next arc
                z_X_curr = (z_X_curr - rho * z_P_curr) / np.sqrt(1 - rho**2)

    def log_density(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluates the JPD using standard marginals and conditional bivariate copulas."""
        df = data[self.nodes].copy()
        log_pdf = np.zeros(len(df))
        Z_df = pd.DataFrame(index=df.index, columns=df.columns)
        
        # 1. Marginals
        for col in self.nodes:
            x = df[col].values
            pdf_vals = self.kdes[col](x)
            log_pdf += np.log(np.maximum(pdf_vals, 1e-10))
            
            u = np.clip(self.ecdfs[col](x), 1e-6, 1 - 1e-6)
            Z_df[col] = stats.norm.ppf(u)
            
        # 2. Conditional Bivariate Copulas
        for node in self.nodes:
            pa = self.parents[node]
            if not pa: continue
            
            z_X_curr = Z_df[node].values.copy()
            
            for j, param in enumerate(self.copula_params[node]):
                rho, weights, std_err, p = param['rho'], param['weights'], param['std_err'], param['parent']
                
                if j == 0:
                    z_P_curr = Z_df[p].values
                else:
                    X_test = Z_df[pa[:j]].values
                    z_P_curr = (Z_df[p].values - (X_test @ weights)) / std_err
                    
                # Bivariate Gaussian Copula log-density formula
                term1 = -0.5 * np.log(1 - rho**2)
                term2 = (rho**2 * (z_X_curr**2 + z_P_curr**2) - 2 * rho * z_X_curr * z_P_curr) / (2 * (1 - rho**2))
                log_pdf += (term1 - term2)
                
                # Step forward through the pair-copula hierarchy
                z_X_curr = (z_X_curr - rho * z_P_curr) / np.sqrt(1 - rho**2)
                
        return log_pdf


# ==============================================================================
# ENSEMBLE WRAPPERS (PYBNESIAN)
# ==============================================================================

class SubaggedUCV:
    """
    Subsample Aggregating (Subagging) Wrapper for Unbiased Cross-Validation (UCV).
    
    Motivation:
    Applying a standard pybnesian Semiparametric BN with UCV directly to datasets 
    with N > 50k causes massive computational and memory overhead. This wrapper trains 
    an ensemble (mixture) of PyBNesian models on random, smaller subsets of data.
    """
    def __init__(self, ground_truth_network, n_estimators: int = 10, base_sample_size: int = 30000):
        """
        Args:
            ground_truth_network: An instantiated PyBNesian network object.
            n_estimators (int): Number of subset models to train.
            base_sample_size (int): Size of the subsets to draw via replacement.
        """
        if pb is None:
            raise ImportError("PyBNesian is required to run the SubaggedUCV wrapper.")
            
        self.ground_truth_network = ground_truth_network
        self.n_estimators = n_estimators
        self.base_sample_size = base_sample_size
        self.models = []

    def fit(self, data: pd.DataFrame):
        """Fits `n_estimators` UCV models on resampled data subsets."""
        self.models = []
        n_rows = len(data)
        sample_size = min(n_rows, self.base_sample_size)
        
        for _ in range(self.n_estimators):
            # Bootstrap resampling with replacement
            indices = np.random.choice(n_rows, size=sample_size, replace=True)
            sample = data.iloc[indices].reset_index(drop=True)

            model = self.ground_truth_network.clone()
            model.fit_wbm(sample, pb.UCV())
            self.models.append(model)

    def slogl(self, data: pd.DataFrame) -> float:
        """
        Evaluates the Sum of Log-Likelihoods (slogl) using a Mixture Model approach.
        Applies the Log-Sum-Exp trick to prevent numerical underflow when combining 
        probabilities from the ensemble.
        """
        if not self.models:
            return 0.0
        
        # Matrix of log-probs: Shape (N_data, N_estimators)
        ll_matrix = np.column_stack([m.logl(data) for m in self.models])
        
        # Log-Sum-Exp trick for numerical stability
        max_ll = np.max(ll_matrix, axis=1) 
        exp_diff = np.exp(ll_matrix - max_ll[:, np.newaxis])
        sum_exp = np.sum(exp_diff, axis=1)
        
        log_ensemble_prob = max_ll + np.log(sum_exp) - np.log(self.n_estimators)
        
        return float(np.sum(log_ensemble_prob))