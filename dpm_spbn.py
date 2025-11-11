import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture
from sklearn.linear_model import LinearRegression
from scipy.stats import norm, multivariate_t, t
import copy
import warnings
from collections import defaultdict, deque
import numpy as np
import warnings
from scipy.special import gammaln, logsumexp
from scipy.stats import t
from joblib import Parallel, delayed


def multivariate_t_logpdf(x, loc, shape, df):
    """
    Stable log-pdf of multivariate Student-t at x.
    shape = scale matrix (covariance-like). df > 0.
    """
    x = np.asarray(x).reshape(-1)
    d = x.size
    # center
    xm = x - np.asarray(loc).reshape(-1)
    # try Cholesky for stable solve and logdet
    try:
        L = np.linalg.cholesky(shape)
        # solve L y = xm
        y = np.linalg.solve(L, xm)
        quad = np.dot(y, y)
        # logdet = 2 * sum(log(diag(L)))
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
    except np.linalg.LinAlgError:
        # fallback: use slogdet and solve via inv (less stable)
        sign, logdet = np.linalg.slogdet(shape)
        if sign <= 0:
            raise np.linalg.LinAlgError("shape matrix not SPD for multivariate t")
        inv = np.linalg.inv(shape)
        quad = float(xm @ (inv @ xm))
    # log normalization constant
    # ln Gamma((df+d)/2) - ln Gamma(df/2) - d/2 * ln(df*pi) - 1/2 ln|shape|
    log_norm = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi) - 0.5 * logdet
    log_kernel = -0.5 * (df + d) * np.log(1.0 + quad / df)
    return float(log_norm + log_kernel)

def conditional_density_t_marginal(bgm, y_val, x_val, y_idx=0, return_log=True):
    """
    Numerically stable conditional density p(y|x) using log-domain for px computations.
    If return_log True -> returns log-density.
    """
    n_components, n_features = bgm.means_.shape
    y_indices = [y_idx]
    x_indices = [i for i in range(n_features) if i != y_idx]

    weights = np.asarray(bgm.weights_, dtype=float)
    means = np.asarray(bgm.means_, dtype=float)
    covs = np.asarray(bgm.covariances_, dtype=float)
    dofs = np.asarray(bgm.degrees_of_freedom_, dtype=float)
    betas = np.asarray(bgm.mean_precision_, dtype=float)

    tiny = 1e-20

    # no-parents: just marginal t for y
    if len(x_indices) == 0:
        densities_log = []
        for k in range(n_components):
            nu_k = float(dofs[k])
            if nu_k <= 0:
                densities_log.append(-np.inf)
                continue
            beta_k = float(betas[k])
            cov_est = covs[k]
            if beta_k <= 0:
                warnings.warn(f"beta_k=={beta_k} for component {k}, forcing small positive")
                beta_k = 1e-12
            D = 1
            W_inv = cov_est * nu_k
            scale_matrix = ((beta_k + 1.0) / beta_k) * W_inv / max(nu_k - D + 1.0, 1e-12)
            scale_y = float(scale_matrix[y_idx, y_idx])
            scale_y = max(scale_y, 1e-300)
            try:
                densities_log.append(t.logpdf(y_val, df=nu_k, loc=float(means[k][y_idx]), scale=np.sqrt(scale_y)))
            except Exception:
                densities_log.append(-np.inf)

        log_weights = np.log(weights + 1e-300)
        log_terms = log_weights + np.array(densities_log)
        # If all components failed, return a tiny floor instead of -inf
        if not np.any(np.isfinite(log_terms)):
            return (np.log(tiny) if return_log else tiny)

        log_density = logsumexp(log_terms)
        if return_log:
            return log_density
        else:
            return max(np.exp(log_density), tiny)

    # with parents
    if x_val.shape[0] != len(x_indices):
        warnings.warn(f"x_val shape {x_val.shape} does not match expected {len(x_indices)}. Returning 0.")
        return (np.log(tiny) if return_log else tiny)

    log_pxs = np.full(n_components, -np.inf)
    cond_logpdfs = np.full(n_components, -np.inf)

    D = n_features
    d_x = len(x_indices)

    for k in range(n_components):
        nu_k = float(dofs[k])
        beta_k = float(betas[k])
        mu = means[k]
        cov_est = covs[k]

        # if df too small, skip safely
        if nu_k <= 0:
            continue

        # predictive df for joint x (dimension d_x)
        df_k = nu_k - D + 1.0
        if df_k <= 0:
            # treat as extremely improbable
            continue

        # build predictive scale matrix (scale = covariance-like)
        if beta_k <= 0:
            warnings.warn(f"beta_k=={beta_k} for component {k}, forcing small positive")
            beta_k = 1e-12
        W_inv = cov_est * nu_k
        scale_matrix = ((beta_k + 1.0) / beta_k) * W_inv / max(nu_k - D + 1.0, 1e-12)

        mu_y = mu[y_indices].reshape(-1)
        mu_x = mu[x_indices].reshape(-1)
        cov_yy = scale_matrix[np.ix_(y_indices, y_indices)]
        cov_yx = scale_matrix[np.ix_(y_indices, x_indices)]
        cov_xy = scale_matrix[np.ix_(x_indices, y_indices)]
        cov_xx = scale_matrix[np.ix_(x_indices, x_indices)]

        # ensure SPD: try Cholesky; if fails, add relative jitter
        jitter = 0.0
        max_tries = 5
        for ttry in range(max_tries):
            try:
                L = np.linalg.cholesky(cov_xx + np.eye(cov_xx.shape[0]) * jitter)
                break
            except np.linalg.LinAlgError:
                # scale jitter relative to diag scale
                diag_scale = np.mean(np.diag(cov_xx)) if np.mean(np.diag(cov_xx)) != 0 else 1.0
                jitter = (10 ** (-6 + ttry)) * max(1.0, diag_scale)
        else:
            # couldn't fix SPD -> skip component
            continue

        # compute inv(cov_xx) efficiently via cho-solve
        inv_cov_xx = np.linalg.inv(cov_xx + np.eye(cov_xx.shape[0]) * jitter)

        # Mahalanobis for x
        diff_x = x_val - mu_x
        mahala = float(diff_x @ (inv_cov_xx @ diff_x))

        # conditional mean and covariance for y|x
        mu_cond = mu_y + cov_yx @ (inv_cov_xx @ diff_x)
        scale_base = cov_yy - cov_yx @ (inv_cov_xx @ cov_xy)
        # clamp tiny negative values (numerical noise)
        if np.isscalar(scale_base):
            if scale_base <= 0.0:
                scale_base = max(float(scale_base), 1e-300)
        else:
            # ensure positive semi-definite (1x1 here but keep general)
            eigvals = np.linalg.eigvalsh(scale_base)
            mn = eigvals.min()
            if mn < 0:
                scale_base = scale_base + np.eye(scale_base.shape[0]) * (-mn + 1e-12)

        df_cond = df_k + d_x
        # scale_cond is a matrix; for scalar y it's scalar
        scale_cond = (df_k + mahala) / max(df_cond, 1e-12) * scale_base

        # compute log p_k(x) robustly using multivariate_t_logpdf
        try:
            log_px = multivariate_t_logpdf(x_val, loc=mu_x, shape=cov_xx, df=df_k)
        except Exception:
            # if something goes wrong, skip component
            continue
        log_pxs[k] = log_px

        # compute log p_k(y|x) (univariate t)
        try:
            # scale_cond may be 1x1 matrix
            sc = float(np.atleast_1d(scale_cond).flatten()[0])
            sc = max(sc, 1e-300)
            cond_log = t.logpdf(float(y_val), df=max(df_cond, 1e-12), loc=float(mu_cond.flatten()[0]), scale=np.sqrt(sc))
            cond_logpdfs[k] = cond_log
        except Exception:
            cond_logpdfs[k] = -np.inf

    # combine weights: log(weight_k) + log_px_k
    log_prior_weights = np.log(weights + 1e-300)
    log_weighted = log_prior_weights + log_pxs  # shape (K,)
    if np.all(~np.isfinite(log_weighted)):
        # everything failed -> fallback
        if return_log:
            return np.log(tiny)
        return tiny

    # normalize to get log gammas: loggamma_k = log_weighted - logsumexp(log_weighted)
    lse = logsumexp(log_weighted)
    log_gammas = log_weighted - lse

    # final log density = logsumexp( loggamma_k + log p_k(y|x) ) where loggamma_k is log(gamma_k) in normal space:
    # But gamma_k are already normalized probabilities in linear space. To mix correctly:
    # density = sum_k gamma_k * p_k(y|x)
    # => in log: log density = logsumexp( loggamma_k_linear + log p_k(y|x) )
    # where loggamma_k_linear = log_gammas (since log_gammas are log of gamma_k)
    terms = log_gammas + cond_logpdfs
    if np.all(~np.isfinite(terms)):
        if return_log:
            return np.log(tiny)
        return tiny

    log_density = logsumexp(terms)
    if return_log:
        return log_density
    else:
        return max(np.exp(log_density), tiny)




class LinearGaussianCPD:
    def __init__(self):
        self.intercept = 0.0
        self.coefficients = None
        self.variance = 1.0
        self.parents = []  # store parent names for consistent ordering

    def learn(self, data, child, parents):
        self.parents = parents  # store parent names

        if not parents:
            # No parents → simple Gaussian
            self.intercept = data[child].mean()
            self.coefficients = np.array([])
            self.variance = data[child].var()
            if self.variance == 0:
                self.variance = 1e-10
        else:
            X = data[parents].values
            y = data[child].values
            reg = LinearRegression().fit(X, y)
            self.intercept = reg.intercept_
            self.coefficients = reg.coef_

            residuals = y - reg.predict(X)
            self.variance = np.var(residuals) if len(residuals) > 1 else 1e-10
            if self.variance == 0:
                self.variance = 1e-10

    def log_density(self, child_val, parents_dict):
        """
        parents_dict: dict {parent_name: value}
        Uses self.parents to ensure correct input order.
        """
        mu = self.intercept
        if self.coefficients is not None and len(self.coefficients) > 0:
            # Get parent values in the same order used during training
            x = np.array([parents_dict[p] for p in self.parents])
            mu += np.dot(self.coefficients, x)

        return norm.logpdf(child_val, loc=mu, scale=np.sqrt(self.variance))

class DPMCPD:
    def __init__(self):
        self.bgm = None
        self.y_idx = 0
        self.columns = None  # store training column order

    def learn(self, data, child, parents):
        # Always store the exact column order used for fitting
        self.columns = [child] + parents
        fit_data = data[self.columns].values

        self.bgm = BayesianGaussianMixture(
            n_components=10,
            covariance_type='full',
            max_iter=10000,
            random_state=42
        )
        self.bgm.fit(fit_data)

        n_features = len(self.columns)
        # Sanity checks (same as before)
        if self.bgm.means_.shape[1] != n_features:
            raise ValueError(f"Unexpected bgm.means_ shape: {self.bgm.means_.shape}")
        if self.bgm.covariances_.shape[1:] != (n_features, n_features):
            raise ValueError(f"Unexpected bgm.covariances_ shape: {self.bgm.covariances_.shape}")
        if len(self.bgm.degrees_of_freedom_) != self.bgm.n_components:
            raise ValueError(f"Unexpected bgm.degrees_of_freedom_ shape: {len(self.bgm.degrees_of_freedom_)}")
        if len(self.bgm.mean_precision_) != self.bgm.n_components:
            raise ValueError(f"Unexpected bgm.mean_precision_ shape: {len(self.bgm.mean_precision_)}")

    def log_density(self, child_val, parents_dict):
        if self.columns is None:
            raise RuntimeError("CPD has not been trained yet.")
        parents_names = self.columns[1:]
        x_val = np.array([parents_dict[p] for p in parents_names], dtype=float)
        log_density = conditional_density_t_marginal(self.bgm, child_val, x_val, y_idx=self.y_idx)
        # floor to avoid -inf on rare underflows
        return float(log_density)


class BayesianNetwork:
    def __init__(self, nodes, edges, cpd_types):
        self.nodes = nodes
        self.parents = {node: [] for node in nodes}
        self.children = defaultdict(list)
        for parent, child in edges:
            self.parents[child].append(parent)
            self.children[parent].append(child)
        self.cpd_types = cpd_types  # dict node -> 'linear_gaussian' or 'dpm'
        self.cpds = {}  # node -> CPD instance

    def get_parents(self, node):
        return self.parents.get(node, [])

    def get_children(self, node):
        return self.children.get(node, [])

    def get_edges(self):
        return [(p, c) for c in self.parents for p in self.parents[c]]

    def has_edge(self, parent, child):
        return parent in self.parents.get(child, [])

    def has_path(self, start, end):
        if start == end:
            return True
        visited = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for child in self.get_children(node):
                if child == end:
                    return True
                stack.append(child)
        return False

    def would_create_cycle(self, parent, child):
        # Adding parent -> child, check if path from child to parent exists
        return self.has_path(child, parent)

    def add_edge(self, parent, child):
        """Add an edge from parent to child."""
        if not self.has_edge(parent, child):
            self.parents[child].append(parent)
            self.children[parent].append(child)

    def remove_edge(self, parent, child):
        """Remove an edge from parent to child."""
        if self.has_edge(parent, child):
            self.parents[child].remove(parent)
            self.children[parent].remove(child)

    def learn_cpds_partial(self, data, nodes):
        """Learn CPDs only for the specified nodes, leaving others unchanged."""
        for node in nodes:
            parents = self.get_parents(node)
            cpd_type = self.cpd_types[node]
            if cpd_type == 'linear_gaussian':
                cpd = LinearGaussianCPD()
            elif cpd_type == 'dpm':
                cpd = DPMCPD()
            else:
                raise ValueError(f"Unknown CPD type: {cpd_type}")
            cpd.learn(data, node, parents)
            self.cpds[node] = cpd

    def learn_cpds(self, data):
        """Learn CPDs for all nodes."""
        self.learn_cpds_partial(data, self.nodes)

    def log_likelihood(self, instance):
        ll = 0.0
        for node in self.nodes:
            cpd = self.cpds[node]
            parents = self.get_parents(node)

            # Prepare dict of parent -> value
            parents_dict = {p: instance[p] for p in parents}
            child_val = instance[node]

            # Use CPD's own stored order for consistency
            ll += cpd.log_density(child_val, parents_dict)
        return ll

    def log_likelihood_dataset(self, data):
        return sum(self.log_likelihood(row.to_dict()) for _, row in data.iterrows())


from joblib import Parallel, delayed

def clone_with_preserved_cpds(current_bn, new_edges, new_cpd_types, nodes_to_invalidate=None):
    """
    Clone a BayesianNetwork, preserving existing CPDs for nodes not in nodes_to_invalidate.
    """
    if nodes_to_invalidate is None:
        nodes_to_invalidate = set()
    else:
        nodes_to_invalidate = set(nodes_to_invalidate)

    new_bn = BayesianNetwork(current_bn.nodes, new_edges, new_cpd_types)
    new_bn.cpds = {}

    if hasattr(current_bn, "cpds"):
        for node in current_bn.nodes:
            if node in nodes_to_invalidate:
                continue
            if node in current_bn.cpds:
                new_bn.cpds[node] = copy.deepcopy(current_bn.cpds[node])

    return new_bn


def _compute_fold_ll(bn_template, train_data, test_data, nodes_to_update):
    bn = copy.deepcopy(bn_template)
    if nodes_to_update is None or len(nodes_to_update) == 0:
        bn.learn_cpds(train_data)
    else:
        bn.learn_cpds_partial(train_data, nodes_to_update)
    return bn.log_likelihood_dataset(test_data)


def _cross_val_mean_test_ll(bn_template, data, k, nodes_to_update=None, n_jobs=-1):
    """
    Return mean test log-likelihood using k-fold CV.
    bn_template may already have CPDs for unaffected nodes; nodes_to_update
    lists nodes whose CPDs should be (re)learned per fold.
    """
    n = len(data)
    if k < 2:
        k = 2
    if k > n:
        k = n
    idx = np.random.permutation(n)
    folds = np.array_split(idx, k)
    fold_tasks = []

    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i]) if k > 1 else np.array([], dtype=int)
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        fold_tasks.append((bn_template, train, test, nodes_to_update))

    lls = Parallel(n_jobs=n_jobs)(
        delayed(_compute_fold_ll)(bn_t, train_d, test_d, nodes_u)
        for bn_t, train_d, test_d, nodes_u in fold_tasks
    )

    return float(np.mean(lls)) if lls else float("-inf")


def _compute_proposal(current_bn, change, train_data, k):
    try:
        if change[0] == 'flip_type':
            node = change[1]
            new_types = current_bn.cpd_types.copy()
            new_types[node] = 'dpm' if new_types[node] == 'linear_gaussian' else 'linear_gaussian'
            new_bn = clone_with_preserved_cpds(current_bn, current_bn.get_edges(), new_types, nodes_to_invalidate=[node])
            nodes_to_update = [node]
        elif change[0] == 'add':
            u, v = change[1], change[2]
            if current_bn.has_edge(u, v) or current_bn.would_create_cycle(u, v):
                return float("-inf"), None, change, None
            new_edges = current_bn.get_edges() + [(u, v)]
            new_bn = clone_with_preserved_cpds(current_bn, new_edges, current_bn.cpd_types, nodes_to_invalidate=[v])
            nodes_to_update = [v]
        elif change[0] == 'delete':
            u, v = change[1], change[2]
            new_edges = [(p, c) for p, c in current_bn.get_edges() if (p, c) != (u, v)]
            new_bn = clone_with_preserved_cpds(current_bn, new_edges, current_bn.cpd_types, nodes_to_invalidate=[v])
            nodes_to_update = [v]
        elif change[0] == 'reverse':
            u, v = change[1], change[2]
            if current_bn.has_edge(v, u):
                return float("-inf"), None, change, None
            temp_bn = copy.deepcopy(current_bn)  # Use a temp copy for cycle check
            temp_bn.remove_edge(u, v)
            if temp_bn.would_create_cycle(v, u):
                return float("-inf"), None, change, None
            new_edges = [(p, c) for p, c in current_bn.get_edges() if (p, c) != (u, v)] + [(v, u)]
            new_bn = clone_with_preserved_cpds(current_bn, new_edges, current_bn.cpd_types, nodes_to_invalidate=[u, v])
            nodes_to_update = [u, v]
        else:
            raise ValueError(f"Unknown change type: {change[0]}")

        new_ll = _cross_val_mean_test_ll(new_bn, train_data, k, nodes_to_update=nodes_to_update)
        return new_ll, new_bn, change, nodes_to_update
    except Exception:
        return float("-inf"), None, change, None


def hill_climbing_validation(
    initial_bn,
    data,
    k,
    epsilon=1e-2,
    patience=0,
    max_iter=1000,
    test_size=0.2,
    machine_tol=1e-15,
    random_state=None,
    n_jobs=-1  # Added for parallelization control
):
    """Hill-climbing with CV on train set and validation on test set using patience logic."""

    def get_reversal(change):
        if change[0] == 'add':
            return ('delete', change[1], change[2])
        elif change[0] == 'delete':
            return ('add', change[1], change[2])
        elif change[0] == 'flip_type':
            return ('flip_type', change[1])
        elif change[0] == 'reverse':
            return ('reverse', change[2], change[1])
        else:
            raise ValueError(f"Unknown change type: {change[0]}")

    rng = np.random.default_rng(random_state)
    n = len(data)
    idx = rng.permutation(n)
    split = int((1 - test_size) * n)
    if split < 1:
        raise ValueError("train partition empty; increase (1 - test_size) * n or reduce test_size")
    train_data = data.iloc[idx[:split]]
    test_data = data.iloc[idx[split:]]

    current_bn = copy.deepcopy(initial_bn)
    current_cv_ll = _cross_val_mean_test_ll(current_bn, train_data, k, n_jobs=n_jobs)
    current_bn.learn_cpds(train_data)
    current_val_ll = current_bn.log_likelihood_dataset(test_data)

    saved_bn = copy.deepcopy(current_bn)
    saved_val_ll = current_val_ll
    saved_cv_ll = current_cv_ll

    tabu = deque(maxlen=patience if patience > 0 else 0)
    cumulative_count = 0
    accumulated_offset = 0.0
    iter_count = 0

    while iter_count < max_iter:
        changes = []

        # --- flip_type changes ---
        for node in current_bn.nodes:
            change = ('flip_type', node)
            if patience > 0 and change in tabu:
                continue
            changes.append(change)

        # --- add edge changes ---
        for u in current_bn.nodes:
            for v in current_bn.nodes:
                if u == v or current_bn.has_edge(u, v):
                    continue
                change = ('add', u, v)
                if patience > 0 and change in tabu:
                    continue
                changes.append(change)

        # --- delete edge changes ---
        for u, v in current_bn.get_edges():
            change = ('delete', u, v)
            if patience > 0 and change in tabu:
                continue
            changes.append(change)

        # --- reverse edge changes ---
        for u, v in current_bn.get_edges():
            change = ('reverse', u, v)
            if patience > 0 and change in tabu:
                continue
            changes.append(change)

        if not changes:
            break

        proposals = Parallel(n_jobs=n_jobs)(
            delayed(_compute_proposal)(current_bn, change, train_data, k)
            for change in changes
        )

        # Filter out invalid proposals
        proposals = [p for p in proposals if p[1] is not None]
        if not proposals:
            break

        proposals.sort(key=lambda x: x[0], reverse=True)
        best_cv_ll, best_bn_candidate, best_change, best_nodes_to_update = proposals[0]

        # Stop if CV improvement is too small
        if best_cv_ll - current_cv_ll < epsilon:
            break

        # Train candidate CPDs on train, evaluate validation on test
        best_bn_candidate.learn_cpds_partial(train_data, best_nodes_to_update)
        new_val_ll = best_bn_candidate.log_likelihood_dataset(test_data)
        delta = new_val_ll - current_val_ll

        if delta + accumulated_offset > machine_tol:
            # Real improvement: accept and reset patience
            current_bn = best_bn_candidate
            current_cv_ll = best_cv_ll
            current_val_ll = new_val_ll

            saved_bn = copy.deepcopy(current_bn)
            saved_val_ll = current_val_ll
            saved_cv_ll = current_cv_ll

            cumulative_count = 0
            accumulated_offset = 0.0
            if patience > 0:
                tabu.clear()
        else:
            # No real improvement: enter patience phase
            current_bn = best_bn_candidate
            current_cv_ll = best_cv_ll
            current_val_ll = new_val_ll
            accumulated_offset += delta

            if patience == 0:
                break
            else:
                cumulative_count += 1
                tabu.append(get_reversal(best_change))
                if cumulative_count > patience:
                    break

        iter_count += 1

    # Final retrain on full data (optional but usually desirable)
    saved_bn.learn_cpds(data)
    return saved_bn