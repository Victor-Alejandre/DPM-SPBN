// This implementation mirrors the implementation of the CAVI algorithm in the Scikit-learn library,
// which is a python implementation of the Dirichlet Process Mixture (DPM) model using Variational Inference proposed
//by Jordan and Blei (2006). The original code can be founded at:
//https://github.com/scikit-learn/scikit-learn/blob/c5497b7f7eacfaff061cf68e09bcd48aa93d4d6b/sklearn/mixture/_bayesian_mixture.py
//The current code is designed to be efficient and leverages the Eigen library for linear algebra operations with 
// the implementation in C++.

#include "dpm/CAVI_CPU.hpp" 
#include <arrow/api.h>
#include <dataset/dataset.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <Eigen/Dense>
#include <random>
#include <limits>
#include <cmath>
#include <numeric>
#include <util/math_constants.hpp>
#include <iostream>
#include <stdexcept>

namespace dpm {

using arrow::Type;
using boost::math::digamma;

const double LOG_2PI = std::log(2.0 * util::pi<double>);
const double EPSILON = 10.0 * std::numeric_limits<double>::epsilon();

static double _log_wishart_norm(double degrees_of_freedom, double log_det_precision_chol, int n_features) {
    double term3 = 0.0;
    for (int i = 0; i < n_features; ++i) {
        term3 += std::lgamma(0.5 * (degrees_of_freedom - i));
    }
    return -(degrees_of_freedom * log_det_precision_chol + 
             degrees_of_freedom * n_features * 0.5 * std::log(2.0) + 
             term3);
}

static double _compute_log_det_cholesky(const Eigen::MatrixXd& matrix_chol) {
    return matrix_chol.diagonal().array().log().sum();
}

// ========================================================================
// KMeans Implementation
// ========================================================================

KMeans::KMeans(int n_clusters, int max_iter, int random_state)
    : n_clusters(n_clusters), max_iter(max_iter), random_state(random_state) {}

Eigen::VectorXi KMeans::fit(const MatrixRowMajor& X) {
    int n_samples = static_cast<int>(X.rows());
    int n_features = static_cast<int>(X.cols());
    
    if (n_samples < n_clusters) {
        Eigen::VectorXi labels(n_samples);
        for(int i=0; i<n_samples; ++i) labels(i) = i;
        return labels;
    }

    std::mt19937 gen(static_cast<uint32_t>(random_state));
    MatrixRowMajor centroids(n_clusters, n_features);

    std::uniform_int_distribution<int> unif_dist(0, n_samples - 1);
    int first_idx = unif_dist(gen);
    centroids.row(0) = X.row(first_idx);

    Eigen::VectorXd dist_sq = (X.rowwise() - centroids.row(0)).rowwise().squaredNorm();

    for (int k = 1; k < n_clusters; ++k) {
        double sum_dist = dist_sq.sum();
        std::uniform_real_distribution<double> rand_val(0.0, sum_dist);
        double target = rand_val(gen);
        double current_sum = 0.0;
        int chosen = 0;
        for (int i = 0; i < n_samples; ++i) {
            current_sum += dist_sq(i);
            if (current_sum >= target) { chosen = i; break; }
        }
        centroids.row(k) = X.row(chosen);
        Eigen::VectorXd new_dists = (X.rowwise() - centroids.row(k)).rowwise().squaredNorm();
        dist_sq = dist_sq.cwiseMin(new_dists);
    }

    Eigen::VectorXi labels(n_samples);
    for (int iter = 0; iter < max_iter; ++iter) {
        bool changed = false;
        for (int i = 0; i < n_samples; ++i) {
            double min_dist = std::numeric_limits<double>::max();
            int best_k = 0;
            for (int k = 0; k < n_clusters; ++k) {
                double d = (X.row(i) - centroids.row(k)).squaredNorm();
                if (d < min_dist) { min_dist = d; best_k = k; }
            }
            if (labels(i) != best_k) changed = true;
            labels(i) = best_k;
        }
        if (iter > 0 && !changed) break;

        centroids.setZero();
        Eigen::VectorXi counts = Eigen::VectorXi::Zero(n_clusters);
        for (int i = 0; i < n_samples; ++i) {
            centroids.row(labels(i)) += X.row(i);
            counts(labels(i))++;
        }
        for (int k = 0; k < n_clusters; ++k) {
            if (counts(k) > 0) centroids.row(k) /= static_cast<double>(counts(k));
        }
    }
    return labels;
}

// ========================================================================
// CAVI Implementation (Stick-Breaking DP)
// ========================================================================

CAVI::CAVI(
    int n_components, double tol, double reg_covar, int max_iter, int n_init,
    std::optional<double> weight_concentration_prior,
    std::optional<double> mean_precision_prior,
    std::optional<Eigen::VectorXd> mean_prior,
    std::optional<double> degrees_of_freedom_prior,
    std::optional<Eigen::MatrixXd> covariance_prior,
    int random_state,
    std::shared_ptr<arrow::DataType> training_type
) : m_n_components(n_components), m_tol(tol), m_reg_covar(reg_covar), 
    m_max_iter(max_iter), m_n_init(n_init),
    m_weight_concentration_prior_user(weight_concentration_prior),
    m_mean_precision_prior_user(mean_precision_prior),
    m_mean_prior_user(mean_prior),
    m_degrees_of_freedom_prior_user(degrees_of_freedom_prior),
    m_covariance_prior_user(covariance_prior),
    m_random_state(random_state), m_training_type(training_type)
{
    m_best_lower_bound = -std::numeric_limits<double>::infinity();
}

void CAVI::init_param(int random_state, const DataFrame& df) {
     switch (m_training_type->id()) {
        case Type::DOUBLE: {
             using MatrixDouble = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
             std::unique_ptr<MatrixDouble> X_ptr = df.to_eigen<false, arrow::DoubleType, false, true>(m_variables);
             _init_param(random_state, *X_ptr);
             break;
        }
        case Type::FLOAT: {
             using MatrixFloat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
             std::unique_ptr<MatrixFloat> X_ptr = df.to_eigen<false, arrow::FloatType, false, true>(m_variables);
             Eigen::Matrix<double, -1, -1, Eigen::RowMajor> X_d = (*X_ptr).cast<double>();
             _init_param(random_state, X_d);
             break;
        }
        default: throw std::invalid_argument("Unsupported training type.");
    }
}

void CAVI::infer(const DataFrame& df, const std::vector<std::string>& variables) {
    m_training_type = df.same_type(variables);
    m_variables = variables;
    _infer(df);
}

void CAVI::_init_param(int random_state, const MatrixRowMajor& X) {
    int n_samples = static_cast<int>(X.rows());
    int n_features = static_cast<int>(X.cols());

    m_resp_buffer.resize(n_samples, m_n_components);
    m_log_resp_buffer.resize(n_samples, m_n_components);
    m_log_prob_buffer.resize(n_samples, m_n_components);
    m_weighted_log_prob_buffer.resize(n_samples, m_n_components);
    m_log_prob_norm_buffer.resize(n_samples);
    m_sqrt_resp_buffer.resize(n_samples);

    m_weight_concentration_1.resize(m_n_components);
    m_weight_concentration_2.resize(m_n_components);
    m_mean_precision.resize(m_n_components);
    m_means_param.resize(m_n_components, n_features);
    m_degrees_of_freedom_param.resize(m_n_components);
    
    m_covariances_param.resize(m_n_components);
    m_precisions_cholesky.resize(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        m_covariances_param[k].resize(n_features, n_features);
        m_precisions_cholesky[k].resize(n_features, n_features);
    }

    m_gp_buffer.nk.resize(m_n_components);
    m_gp_buffer.means.resize(m_n_components, n_features);
    m_gp_buffer.covariances.resize(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        m_gp_buffer.covariances[k].resize(n_features, n_features);
    }

    m_weight_concentration_prior_ = m_weight_concentration_prior_user.value_or(1.0 / m_n_components);
    m_mean_precision_prior_ = m_mean_precision_prior_user.value_or(1.0);

    if (m_mean_prior_user.has_value()) {
        m_mean_prior_ = m_mean_prior_user.value();
    } else {
        m_mean_prior_ = X.colwise().mean();
    }

    if (m_degrees_of_freedom_prior_user.has_value()) {
        m_degrees_of_freedom_prior_ = m_degrees_of_freedom_prior_user.value();
    } else {
        m_degrees_of_freedom_prior_ = static_cast<double>(n_features);
    }

    if (m_covariance_prior_user.has_value()) {
        m_covariance_prior_ = m_covariance_prior_user.value();
    } else {
        Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();
        m_covariance_prior_ = (centered.transpose() * centered) / double(n_samples - 1);
    }

    KMeans kmeans(m_n_components, 100, random_state); 
    Eigen::VectorXi labels = kmeans.fit(X);

    m_resp_buffer.setZero();
    for (int i = 0; i < n_samples; ++i) {
        m_resp_buffer(i, labels(i)) = 1.0;
    }

    _estimate_gaussian_parameters(X, m_resp_buffer, m_reg_covar);
    _estimate_weights();
    _estimate_means();
    _estimate_precisions();
}

void CAVI::_estimate_gaussian_parameters(
    const MatrixRowMajor& X, 
    const MatrixRowMajor& resp, 
    double reg_covar
) {
    m_gp_buffer.nk = resp.colwise().sum(); 
    m_gp_buffer.nk.array() += EPSILON;

    m_gp_buffer.means = (resp.transpose() * X).array().colwise() / m_gp_buffer.nk.array();

    Eigen::MatrixXd weighted_diff(X.rows(), X.cols());

    for (int k = 0; k < m_n_components; ++k) {
        m_sqrt_resp_buffer = resp.col(k).cwiseSqrt();
        weighted_diff = (X.rowwise() - m_gp_buffer.means.row(k)).array().colwise() * m_sqrt_resp_buffer.array();
        
        m_gp_buffer.covariances[k].noalias() = weighted_diff.transpose() * weighted_diff;
        
        m_gp_buffer.covariances[k] /= m_gp_buffer.nk(k);
        m_gp_buffer.covariances[k].diagonal().array() += reg_covar;
    }
}

void CAVI::_estimate_weights() {
    double sum_nj = 0.0;
    for (int k = m_n_components - 1; k >= 0; --k) {
        m_weight_concentration_1(k) = 1.0 + m_gp_buffer.nk(k);
        m_weight_concentration_2(k) = m_weight_concentration_prior_ + sum_nj;
        sum_nj += m_gp_buffer.nk(k);
    }
}

Eigen::VectorXd CAVI::_estimate_log_weights() {
    Eigen::VectorXd log_weights(m_n_components);
    double sum_digamma_b = 0.0;
    for(int k = 0; k < m_n_components; ++k) {
        double digamma_sum = digamma(m_weight_concentration_1(k) + m_weight_concentration_2(k));
        double digamma_a = digamma(m_weight_concentration_1(k));
        double digamma_b = digamma(m_weight_concentration_2(k));
        
        log_weights(k) = digamma_a - digamma_sum + sum_digamma_b;
        sum_digamma_b += (digamma_b - digamma_sum);
    }
    return log_weights;
}

void CAVI::_estimate_means() {
    m_mean_precision = m_gp_buffer.nk.array() + m_mean_precision_prior_;
    Eigen::MatrixXd num = (m_mean_prior_ * m_mean_precision_prior_).transpose().replicate(m_n_components, 1);
    num.array() += m_gp_buffer.means.array().colwise() * m_gp_buffer.nk.array();
    m_means_param = num.array().colwise() / m_mean_precision.array();
}

void CAVI::_estimate_precisions() {
    m_degrees_of_freedom_param = m_gp_buffer.nk.array() + m_degrees_of_freedom_prior_;
    
    int n_features = (int)m_means_param.cols();
    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n_features, n_features);

    for (int k = 0; k < m_n_components; ++k) {
        Eigen::VectorXd diff = m_gp_buffer.means.row(k).transpose() - m_mean_prior_;
        
        m_covariances_param[k] = m_covariance_prior_ + (m_gp_buffer.nk(k) * m_gp_buffer.covariances[k]);
        
        double scale = (m_mean_precision_prior_ * m_gp_buffer.nk(k)) / m_mean_precision(k);
        m_covariances_param[k].noalias() += scale * (diff * diff.transpose());
        
        m_covariances_param[k] /= m_degrees_of_freedom_param(k);

        Eigen::LLT<Eigen::MatrixXd> llt(m_covariances_param[k]);
        double current_jitter = 1e-6;
        Eigen::MatrixXd cov_copy = m_covariances_param[k];
        
        while (llt.info() != Eigen::Success && current_jitter < 1.0) {
            cov_copy = m_covariances_param[k];
            cov_copy.diagonal().array() += current_jitter;
            llt.compute(cov_copy);
            current_jitter *= 10.0;
        }
        
        if (llt.info() != Eigen::Success) {
            cov_copy = m_covariance_prior_;
            llt.compute(cov_copy);
        }
        
        m_covariances_param[k] = cov_copy;
        m_precisions_cholesky[k] = llt.matrixL().solve(I).transpose();
    }
}

void CAVI::_estimate_log_prob(const MatrixRowMajor& X) {
    int n_samples = (int)X.rows();
    int n_features = (int)X.cols();
    
    Eigen::VectorXd log_det_chol(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        log_det_chol(k) = _compute_log_det_cholesky(m_precisions_cholesky[k]);
    }
    
    Eigen::VectorXd log_dof = m_degrees_of_freedom_param.array().log();
    Eigen::VectorXd term_bayesian(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        double digamma_sum = 0.0;
        for(int i=0; i<n_features; ++i) {
            digamma_sum += digamma(0.5 * (m_degrees_of_freedom_param(k) - i));
        }
        double log_lambda = n_features * std::log(2.0) + digamma_sum;
        term_bayesian(k) = 0.5 * (log_lambda - double(n_features) / m_mean_precision(k));
    }

    Eigen::MatrixXd y(n_samples, n_features);
    Eigen::VectorXd sq_y(n_samples);

    for (int k = 0; k < m_n_components; ++k) {
        y.noalias() = (X.rowwise() - m_means_param.row(k)).matrix() * m_precisions_cholesky[k];
        sq_y = y.rowwise().squaredNorm();
        double constant_term = log_det_chol(k) - 0.5 * n_features * log_dof(k) + term_bayesian(k) - 0.5 * n_features * LOG_2PI;
        m_log_prob_buffer.col(k) = constant_term - 0.5 * sq_y.array();
    }
}

double CAVI::_compute_lower_bound(const MatrixRowMajor& log_resp, const Eigen::VectorXd& log_prob_norm) {
    int n_features = (int)m_means_param.cols();
    
    Eigen::VectorXd log_det_prec_chol(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        double raw_log_det = _compute_log_det_cholesky(m_precisions_cholesky[k]);
        log_det_prec_chol(k) = raw_log_det - 0.5 * n_features * std::log(m_degrees_of_freedom_param(k));
    }
    
    double log_wishart = 0.0;
    for(int k=0; k<m_n_components; ++k) {
        log_wishart += _log_wishart_norm(m_degrees_of_freedom_param(k), log_det_prec_chol(k), n_features);
    }
    
    double log_norm_weight = 0.0;
    for(int k=0; k<m_n_components; ++k) {
        log_norm_weight -= (std::lgamma(m_weight_concentration_1(k)) + 
                            std::lgamma(m_weight_concentration_2(k)) - 
                            std::lgamma(m_weight_concentration_1(k) + m_weight_concentration_2(k)));
    }
    
    Eigen::MatrixXd resp = log_resp.array().exp();
    double entropy_term = -(resp.array() * log_resp.array()).sum();
    double mean_prec_term = 0.5 * n_features * m_mean_precision.array().log().sum();
    
    return entropy_term - log_wishart - log_norm_weight - mean_prec_term;
}

void CAVI::_infer(const DataFrame& df) {
    if (!m_data_cached) {
        switch (m_training_type->id()) {
            case Type::DOUBLE: {
                using MatrixDouble = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
                std::unique_ptr<MatrixDouble> X_ptr = df.to_eigen<false, arrow::DoubleType, false, true>(m_variables);
                m_X_cached = *X_ptr;
                break;
            }
            case Type::FLOAT: {
                 using MatrixFloat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
                 std::unique_ptr<MatrixFloat> X_ptr = df.to_eigen<false, arrow::FloatType, false, true>(m_variables);
                 m_X_cached = (*X_ptr).cast<double>();
                 break;
            }
            default: throw std::invalid_argument("Unsupported training type.");
        }
        m_data_cached = true;
    }

    m_best_lower_bound = -std::numeric_limits<double>::infinity();

    for (int init = 0; init < m_n_init; ++init) {
        _init_param(m_random_state + init, m_X_cached);

        double lower_bound = -std::numeric_limits<double>::infinity();
        
        for (int iter = 0; iter < m_max_iter; ++iter) {
            double prev_lower_bound = lower_bound;

            _estimate_log_prob(m_X_cached);
            Eigen::VectorXd log_weights = _estimate_log_weights();
            m_weighted_log_prob_buffer = m_log_prob_buffer.rowwise() + log_weights.transpose();
            
            for(int i=0; i<m_X_cached.rows(); ++i) {
                double max_val = m_weighted_log_prob_buffer.row(i).maxCoeff();
                double sum_exp = (m_weighted_log_prob_buffer.row(i).array() - max_val).exp().sum();
                m_log_prob_norm_buffer(i) = max_val + std::log(sum_exp);
            }
            
            m_log_resp_buffer = m_weighted_log_prob_buffer.colwise() - m_log_prob_norm_buffer;
            m_resp_buffer = m_log_resp_buffer.array().exp();
            
            _estimate_gaussian_parameters(m_X_cached, m_resp_buffer, m_reg_covar);
            _estimate_weights();
            _estimate_means();
            _estimate_precisions();
            
            lower_bound = _compute_lower_bound(m_log_resp_buffer, m_log_prob_norm_buffer);
            double change = lower_bound - prev_lower_bound;
            if (std::abs(change) / m_X_cached.rows() < m_tol) break;
        }

        if (lower_bound > m_best_lower_bound) {
            m_best_lower_bound = lower_bound;
            m_best_weight_concentration_1 = m_weight_concentration_1;
            m_best_weight_concentration_2 = m_weight_concentration_2;
            m_best_mean_precision = m_mean_precision;
            m_best_means_param = m_means_param;
            m_best_degrees_of_freedom = m_degrees_of_freedom_param;
            m_best_covariances_param = m_covariances_param;
            m_best_precisions_cholesky = m_precisions_cholesky;
        }
    }
    
    // --- POPULATE INHERITED MEMBERS (Interfacing with DPM) ---
    m_mixture_weights.resize(m_n_components);
    double remaining_stick = 1.0;
    for (int t = 0; t < m_n_components; ++t) {
        double expected_v = m_best_weight_concentration_1(t) / (m_best_weight_concentration_1(t) + m_best_weight_concentration_2(t));
        m_mixture_weights(t) = expected_v * remaining_stick;
        remaining_stick *= (1.0 - expected_v); 
    }
    m_mixture_weights /= m_mixture_weights.sum(); // Normalize safely
    
    m_means.resize(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        m_means[k] = m_best_means_param.row(k).transpose();
    }
    
    m_covariances.resize(m_n_components);
    m_degrees_of_freedom.resize(m_n_components);
    
    int d = (int)m_best_means_param.cols();

    for(int k=0; k<m_n_components; ++k) {
         // 1. Recover the Expected Covariance Matrix = (nu_k * W_k)^{-1}
         Eigen::MatrixXd U = m_best_precisions_cholesky[k];
         Eigen::MatrixXd I = Eigen::MatrixXd::Identity(U.rows(), U.cols());
         Eigen::MatrixXd U_inv = U.triangularView<Eigen::Upper>().solve(I);
         Eigen::MatrixXd expected_cov = U_inv.transpose() * U_inv; 

         // 2. Fetch Variational Parameters for cluster k
         double nu_k = m_best_degrees_of_freedom(k);
         double beta_k = m_best_mean_precision(k);
         
         // 3. Compute Exact Predictive Degrees of Freedom
         double nu_pred = nu_k - d + 1.0;
         m_degrees_of_freedom[k] = nu_pred;
         
         // 4. Compute Exact Predictive Scale Matrix
         // expected_cov = W_k^{-1} / nu_k.
         // We need Sigma_pred = ((beta_k + 1) / (beta_k * nu_pred)) * W_k^{-1}
         // Therefore, the scale factor to map expected_cov to Sigma_pred is:
         double scale_factor = (nu_k * (beta_k + 1.0)) / (beta_k * nu_pred);
         
         m_covariances[k] = expected_cov * scale_factor;
    }
}

} // namespace dpm