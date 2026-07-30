#include "dpm/CAVI_ALPHA.hpp"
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

DPCAVI::DPCAVI(
    int n_components, double tol, double reg_covar, int max_iter, int n_init,
    std::optional<double> s1_prior,
    std::optional<double> s2_prior,
    std::optional<double> mean_precision_prior,
    std::optional<Eigen::VectorXd> mean_prior,
    std::optional<double> degrees_of_freedom_prior,
    std::optional<Eigen::MatrixXd> covariance_prior,
    int random_state,
    std::shared_ptr<arrow::DataType> training_type
) : m_n_components(n_components), m_tol(tol), m_reg_covar(reg_covar), 
    m_max_iter(max_iter), m_n_init(n_init),
    m_s1_user(s1_prior), m_s2_user(s2_prior),
    m_mean_precision_prior_user(mean_precision_prior),
    m_mean_prior_user(mean_prior),
    m_degrees_of_freedom_prior_user(degrees_of_freedom_prior),
    m_covariance_prior_user(covariance_prior),
    m_random_state(random_state), m_training_type(training_type)
{
    m_best_lower_bound = -std::numeric_limits<double>::infinity();
}

void DPCAVI::init_param(int random_state, const DataFrame& df) {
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

void DPCAVI::infer(const DataFrame& df, const std::vector<std::string>& variables) {
    m_training_type = df.same_type(variables);
    m_variables = variables;
    _infer(df);
}

void DPCAVI::_init_param(int random_state, const MatrixRowMajor& X) {
    int n_samples = static_cast<int>(X.rows());
    int n_features = static_cast<int>(X.cols());

    m_resp_buffer.resize(n_samples, m_n_components);
    m_log_resp_buffer.resize(n_samples, m_n_components);
    m_log_prob_buffer.resize(n_samples, m_n_components);
    m_weighted_log_prob_buffer.resize(n_samples, m_n_components);
    m_log_prob_norm_buffer.resize(n_samples);
    m_sqrt_resp_buffer.resize(n_samples);

    m_gamma1.resize(m_n_components - 1);
    m_gamma2.resize(m_n_components - 1);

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

    // Set DP stick breaking priors
    m_s1 = m_s1_user.value_or(1.0);
    m_s2 = m_s2_user.value_or(1.0);
    m_w1 = m_s1 + m_n_components - 1; // Constant shape
    m_w2 = m_s2; // Init rate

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

void DPCAVI::_estimate_gaussian_parameters(const MatrixRowMajor& X, const MatrixRowMajor& resp, double reg_covar) {
    m_gp_buffer.nk = resp.colwise().sum(); 
    m_gp_buffer.nk.array() += EPSILON;

    m_gp_buffer.means = (resp.transpose() * X).array().colwise() / m_gp_buffer.nk.array();

    // OPTIMIZATION: Hoist 'weighted_diff' allocation outside the loop
    Eigen::MatrixXd weighted_diff(X.rows(), X.cols());

    for (int k = 0; k < m_n_components; ++k) {
        m_sqrt_resp_buffer = resp.col(k).cwiseSqrt();
        
        // Compute the weighted difference inplace
        weighted_diff = (X.rowwise() - m_gp_buffer.means.row(k)).array().colwise() * m_sqrt_resp_buffer.array();
        
        // OPTIMIZATION: Use .noalias() for the empirical covariance transpose multiplication
        m_gp_buffer.covariances[k].noalias() = weighted_diff.transpose() * weighted_diff;
        
        m_gp_buffer.covariances[k] /= m_gp_buffer.nk(k);
        m_gp_buffer.covariances[k].diagonal().array() += reg_covar;
    }
}

void DPCAVI::_estimate_weights() {
    double eq_alpha = m_w1 / m_w2;
    
    // O(K) First pass gamma estimation using reverse cumulative sum
    double sum_nj = 0.0;
    for (int t = m_n_components - 2; t >= 0; --t) {
        sum_nj += m_gp_buffer.nk(t + 1);
        m_gamma1(t) = 1.0 + m_gp_buffer.nk(t);
        m_gamma2(t) = eq_alpha + sum_nj;
    }

    // Update w2 (rate parameter of alpha)
    double sum_e_log_1_v = 0.0;
    for (int t = 0; t < m_n_components - 1; ++t) {
        sum_e_log_1_v += (digamma(m_gamma2(t)) - digamma(m_gamma1(t) + m_gamma2(t)));
    }
    m_w2 = m_s2 - sum_e_log_1_v;

    // O(K) Second pass to strictly sync gamma2 with updated eq_alpha
    eq_alpha = m_w1 / m_w2;
    sum_nj = 0.0;
    for (int t = m_n_components - 2; t >= 0; --t) {
        sum_nj += m_gp_buffer.nk(t + 1);
        m_gamma2(t) = eq_alpha + sum_nj;
    }
}

void DPCAVI::_estimate_means() {
    m_mean_precision = m_gp_buffer.nk.array() + m_mean_precision_prior_;
    Eigen::MatrixXd num = (m_mean_prior_ * m_mean_precision_prior_).transpose().replicate(m_n_components, 1);
    num.array() += m_gp_buffer.means.array().colwise() * m_gp_buffer.nk.array();
    m_means_param = num.array().colwise() / m_mean_precision.array();
}

void DPCAVI::_estimate_precisions() {
    m_degrees_of_freedom_param = m_gp_buffer.nk.array() + m_degrees_of_freedom_prior_;
    int n_features = (int)m_means_param.cols();
    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n_features, n_features);

    for (int k = 0; k < m_n_components; ++k) {
        Eigen::VectorXd diff = m_gp_buffer.means.row(k).transpose() - m_mean_prior_;
        
        // 1. Optimize: Evaluate base without 'term_mean' allocation
        m_covariances_param[k] = m_covariance_prior_ + (m_gp_buffer.nk(k) * m_gp_buffer.covariances[k]);
        
        // 2. Optimize: Use .noalias() += for the outer product update
        double scale = (m_mean_precision_prior_ * m_gp_buffer.nk(k)) / m_mean_precision(k);
        m_covariances_param[k].noalias() += scale * (diff * diff.transpose());
        m_covariances_param[k] /= m_degrees_of_freedom_param(k);

        // 3. Robustness: Dynamic Jitter for Cholesky
        Eigen::LLT<Eigen::MatrixXd> llt(m_covariances_param[k]);
        double current_jitter = 1e-6;
        Eigen::MatrixXd cov_copy = m_covariances_param[k];
        
        while (llt.info() != Eigen::Success && current_jitter < 1.0) {
            cov_copy = m_covariances_param[k];
            cov_copy.diagonal().array() += current_jitter; 
            llt.compute(cov_copy);
            current_jitter *= 10.0;
        }
        
        // Fallback to prior if entirely degenerate
        if (llt.info() != Eigen::Success) {
            cov_copy = m_covariance_prior_;
            llt.compute(cov_copy);
        }
        
        m_covariances_param[k] = cov_copy;
        m_precisions_cholesky[k] = llt.matrixL().solve(I).transpose();
    }
}

void DPCAVI::_estimate_log_prob(const MatrixRowMajor& X) {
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

    // OPTIMIZATION: Hoist temporary matrix and vector allocations outside the loop
    Eigen::MatrixXd y(n_samples, n_features);
    Eigen::VectorXd sq_y(n_samples);

    for (int k = 0; k < m_n_components; ++k) {
        // OPTIMIZATION: Use .noalias() to avoid implicit temporary buffer creation
        y.noalias() = (X.rowwise() - m_means_param.row(k)).matrix() * m_precisions_cholesky[k];
        
        sq_y = y.rowwise().squaredNorm();
        
        // OPTIMIZATION: Condense all scalar additions into a single constant term
        // This reduces the number of full passes over the column array from 3 down to 1.
        double constant_term = log_det_chol(k) - 0.5 * n_features * log_dof(k) + term_bayesian(k) - 0.5 * n_features * LOG_2PI;
        
        m_log_prob_buffer.col(k) = constant_term - 0.5 * sq_y.array();
    }
}

Eigen::VectorXd DPCAVI::_estimate_log_weights() {
    Eigen::VectorXd log_weights(m_n_components);
    double sum_e_log_1_v = 0.0;
    
    for (int t = 0; t < m_n_components - 1; ++t) {
        double digamma_both = digamma(m_gamma1(t) + m_gamma2(t));
        double e_log_v = digamma(m_gamma1(t)) - digamma_both;
        double e_log_1_v = digamma(m_gamma2(t)) - digamma_both;
        
        log_weights(t) = e_log_v + sum_e_log_1_v;
        sum_e_log_1_v += e_log_1_v;
    }
    
    // For the truncated T component, V_T = 1, so E[log V_T] = 0.
    log_weights(m_n_components - 1) = sum_e_log_1_v; 
    
    return log_weights;
}

double DPCAVI::_compute_lower_bound(const MatrixRowMajor& log_resp, const Eigen::VectorXd& log_prob_norm) {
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
    
    Eigen::MatrixXd resp = log_resp.array().exp();
    double entropy_term = -(resp.array() * log_resp.array()).sum();
    double mean_prec_term = 0.5 * n_features * m_mean_precision.array().log().sum();
    
    // Stick breaking and Alpha KL calculations
    double e_log_alpha = digamma(m_w1) - std::log(m_w2);
    double eq_alpha = m_w1 / m_w2;
    double log_stick_bound = 0.0;
    
    // KL(q(alpha) || p(alpha)) -
    double kl_alpha = m_w1 * std::log(m_w2) - m_s1 * std::log(m_s2) 
                    - std::lgamma(m_w1) + std::lgamma(m_s1) 
                    + (m_w1 - m_s1) * e_log_alpha 
                    - (m_w2 - m_s2) * eq_alpha;
    log_stick_bound -= kl_alpha;
    
    // KL(q(V) || p(V|alpha))
    for (int t = 0; t < m_n_components - 1; ++t) {
        double digamma_both = digamma(m_gamma1(t) + m_gamma2(t));
        double e_log_v = digamma(m_gamma1(t)) - digamma_both;
        double e_log_1_v = digamma(m_gamma2(t)) - digamma_both;
        
        double e_log_p_v = e_log_alpha + (eq_alpha - 1.0) * e_log_1_v;
        
        double e_log_q_v = -std::lgamma(m_gamma1(t)) - std::lgamma(m_gamma2(t)) + std::lgamma(m_gamma1(t) + m_gamma2(t))
                         + (m_gamma1(t) - 1.0) * e_log_v 
                         + (m_gamma2(t) - 1.0) * e_log_1_v;
                         
        log_stick_bound += (e_log_p_v - e_log_q_v);
    }
    
    return entropy_term - log_wishart + log_stick_bound - mean_prec_term;
}

void DPCAVI::_infer(const DataFrame& df) {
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
            m_best_gamma1 = m_gamma1;
            m_best_gamma2 = m_gamma2;
            m_best_w2 = m_w2;
            m_best_mean_precision = m_mean_precision;
            m_best_means_param = m_means_param;
            m_best_degrees_of_freedom = m_degrees_of_freedom_param;
            m_best_covariances_param = m_covariances_param;
            m_best_precisions_cholesky = m_precisions_cholesky;
        }
    }
    
    // --- POPULATE INHERITED MEMBERS (Interfacing with Base class) ---
    // 1. Convert stick length expectations to standard mixture weights
    m_mixture_weights.resize(m_n_components);
    double remaining_stick = 1.0;
    for (int t = 0; t < m_n_components - 1; ++t) {
        double expected_v = m_best_gamma1(t) / (m_best_gamma1(t) + m_best_gamma2(t));
        m_mixture_weights(t) = expected_v * remaining_stick;
        remaining_stick *= (1.0 - expected_v);
    }
    m_mixture_weights(m_n_components - 1) = remaining_stick;
    
    // 2. Export Means
    m_means.resize(m_n_components);
    for(int k=0; k<m_n_components; ++k) {
        m_means[k] = m_best_means_param.row(k).transpose();
    }
    
    // 3. APPLY PREDICTIVE MARGINAL TRANSLATION (CRITICAL FIX)
    int d = (int)m_best_means_param.cols();
    m_covariances.resize(m_n_components);
    m_degrees_of_freedom.resize(m_n_components);
    
    for(int k=0; k<m_n_components; ++k) {
         // Recover the base scale matrix W_k from the internal precision Cholesky
         // Internal precisions_cholesky stores L such that LL^T = nu_k * W_k
         Eigen::MatrixXd U = m_best_precisions_cholesky[k];
         Eigen::MatrixXd I = Eigen::MatrixXd::Identity(d, d);
         Eigen::MatrixXd U_inv = U.triangularView<Eigen::Upper>().solve(I);
         Eigen::MatrixXd expected_cov = U_inv.transpose() * U_inv; // This is (nu_k * W_k)^-1

         double nu_k = m_best_degrees_of_freedom(k);
         double beta_k = m_best_mean_precision(k);
         
         // Compute Exact Predictive Parameters
         double nu_pred = nu_k - d + 1.0;
         m_degrees_of_freedom[k] = nu_pred;
         
         // Scale factor maps expected_cov -> Sigma_pred
         // Factor = (nu_k / nu_pred) * ((beta_k + 1) / beta_k)
         double scale_factor = (nu_k * (beta_k + 1.0)) / (beta_k * nu_pred);
         
         m_covariances[k] = expected_cov * scale_factor;
    }
}

} // namespace dpm