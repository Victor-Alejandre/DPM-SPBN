#include "dpm/MemoizedCAVI.hpp" 
#include <arrow/api.h>
#include <dataset/dataset.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <Eigen/Dense>
#include <random>
#include <limits>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <util/math_constants.hpp>
#include <iostream>
#include <stdexcept>
#include <omp.h>

namespace dpm {

using arrow::Type;
using boost::math::digamma;

const double LOG_2PI = std::log(2.0 * util::pi<double>);
const double MIN_N_K = 1e-9; 

// ============================================================================
// Constructor
// ============================================================================

MemoizedCAVI::MemoizedCAVI(
    int n_components, int batch_size, double tol, double reg_covar, int max_iter, int n_init,
    int birth_freq, int birth_max_iter,
    std::optional<double> weight_concentration_prior, std::optional<double> mean_precision_prior,
    std::optional<Eigen::VectorXd> mean_prior, std::optional<double> degrees_of_freedom_prior,
    std::optional<Eigen::MatrixXd> covariance_prior, int random_state,
    std::shared_ptr<arrow::DataType> training_type, std::vector<std::string> variables)
    : m_n_components(n_components), m_batch_size(batch_size), m_tol(tol), m_reg_covar(reg_covar),
      m_max_iter(max_iter), m_n_init(n_init), m_birth_freq(birth_freq), m_birth_max_iter(birth_max_iter), 
      m_weight_concentration_prior_user(weight_concentration_prior),
      m_mean_precision_prior_user(mean_precision_prior), 
      m_mean_prior_user(mean_prior),
      m_degrees_of_freedom_prior_user(degrees_of_freedom_prior), 
      m_covariance_prior_user(covariance_prior),
      m_random_state(random_state),
      m_rng(static_cast<uint32_t>(random_state)),  // initialise here; re-seeded at infer() start
      m_training_type(training_type), 
      m_variables(variables),
      m_has_active_birth(false) {}

// ============================================================================
// Portable cross-platform random primitives
//
// std::shuffle and std::discrete_distribution are mandated by the standard to
// produce a correct distribution but their *exact sequences* are
// implementation-defined.  GCC/libstdc++ and MSVC use different algorithms and
// consume different numbers of draws from the underlying engine for the same
// call.  Because m_rng is shared and advances monotonically, any divergence in
// draws-consumed propagates to every subsequent random decision in the run,
// making Windows and Linux results irreconcilably different.
//
// The two replacements below are fully specified and produce bit-identical
// output on every conforming C++17 implementation.
// ============================================================================

// Fisher-Yates backward shuffle — identical to GCC's direction.
// Consumes exactly (n-1) draws from m_rng for a vector of size n.
void MemoizedCAVI::_portable_shuffle(std::vector<int>& v) {
    for (int i = static_cast<int>(v.size()) - 1; i > 0; --i) {
        std::uniform_int_distribution<int> d(0, i);
        std::swap(v[i], v[d(m_rng)]);
    }
}

// Linear cumulative-sum discrete sampler.
// Consumes exactly 1 draw from m_rng regardless of the number of categories.
int MemoizedCAVI::_portable_discrete(const double* weights, int n) {
    double total = 0.0;
    for (int i = 0; i < n; ++i) total += weights[i];
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(m_rng);
    double cumsum = 0.0;
    for (int i = 0; i < n; ++i) {
        cumsum += weights[i];
        if (r <= cumsum) return i;
    }
    return n - 1; // numerical fallback (r == total exactly)
}

// ============================================================================
// infer
// ============================================================================

void MemoizedCAVI::infer(const DataFrame& df, const std::vector<std::string>& variables) {
    m_variables = variables;
    auto dataset = df.to_eigen<false, arrow::DoubleType>(m_variables);
    m_X_cached = *dataset;
    m_N_total = m_X_cached.rows();
    int D = m_X_cached.cols();
    
    // Seed the single shared generator once per infer() call so that the
    // full run is reproducible from m_random_state and nothing else.
    m_rng.seed(static_cast<uint32_t>(m_random_state));

    // --- PRE-SHUFFLE THE DATASET ---
    std::vector<int> indices(m_N_total);
    std::iota(indices.begin(), indices.end(), 0);
    _portable_shuffle(indices);

    MatrixRowMajor X_shuffled(m_N_total, D);
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)m_N_total; ++i) {
        X_shuffled.row(i) = m_X_cached.row(indices[i]);
    }
    m_X_cached = std::move(X_shuffled);
    
    if (m_batch_size <= 0) {
        int max_batches = 100;
        m_batch_size = std::max(256, static_cast<int>(
            std::ceil(static_cast<double>(m_N_total) / max_batches)));
    }
    m_B = static_cast<int>(std::ceil(static_cast<double>(m_N_total) / m_batch_size));

    // --- PRIORS ---
    m_weight_concentration_prior = m_weight_concentration_prior_user.value_or(1.0 / m_n_components);
    m_mean_precision_prior       = m_mean_precision_prior_user.value_or(1.0);
    Eigen::VectorXd data_mean    = m_X_cached.colwise().mean().transpose();
    m_mean_prior                 = m_mean_prior_user.value_or(data_mean);
    m_degrees_of_freedom_prior   = m_degrees_of_freedom_prior_user.value_or(static_cast<double>(D));

    if (!m_covariance_prior_user.has_value()) {
        int N_init = static_cast<int>(m_X_cached.rows());
        Eigen::MatrixXd centered = m_X_cached.rowwise() - data_mean.transpose();
        m_covariance_prior = (centered.transpose() * centered)
                           / (N_init > 1 ? N_init - 1.0 : 1.0);
        m_covariance_prior.diagonal().array() += 1e-6; 
    } else {
        m_covariance_prior = m_covariance_prior_user.value();
    }

    // --- ALLOCATE BUFFERS ---
    m_batch_N = Eigen::MatrixXd::Zero(m_B, m_n_components);
    m_batch_X.assign(m_B, Eigen::MatrixXd::Zero(m_n_components, D));
    m_batch_XX.assign(m_B, std::vector<Eigen::MatrixXd>(
        m_n_components, Eigen::MatrixXd::Zero(D, D)));
    m_batch_entropy_pairs.assign(m_B, Eigen::MatrixXd::Zero(m_n_components, m_n_components));

    m_global_N = Eigen::VectorXd::Zero(m_n_components);
    m_global_X = Eigen::MatrixXd::Zero(m_n_components, D);
    m_global_XX.assign(m_n_components, Eigen::MatrixXd::Zero(D, D));
    m_global_entropy_pairs = Eigen::MatrixXd::Zero(m_n_components, m_n_components);
    m_global_entropy = 0.0;

    _initialize_parameters(m_X_cached);

    // --- PER-THREAD ACCUMULATION BUFFERS ---
    int num_threads = omp_get_max_threads();
    std::vector<Eigen::VectorXd>                    thread_N(num_threads);
    std::vector<Eigen::MatrixXd>                    thread_X(num_threads);
    std::vector<std::vector<Eigen::MatrixXd>>       thread_XX(num_threads);
    std::vector<Eigen::MatrixXd>                    thread_pair_ent(num_threads);
    // Per-thread entropy buckets: summed in deterministic thread-id order
    // (avoids non-associative OpenMP reduction across varying thread counts).
    std::vector<double>                             thread_entropy(num_threads, 0.0);

    // Batch visit order — shuffled once per epoch with the shared m_rng.
    std::vector<int> batch_order(m_B);
    std::iota(batch_order.begin(), batch_order.end(), 0);

    double prev_epoch_elbo = -std::numeric_limits<double>::infinity();

    for (int iter = 0; iter < m_max_iter; ++iter) {
        
        // --- PHASE 1: DYNAMIC BIRTH MOVE ---
        int max_opencl_components = 48000 / ((D * D + D + 1) * static_cast<int>(sizeof(double)));
        
        if (m_birth_freq > 0 && iter > 0 && iter % m_birth_freq == 0
                && m_n_components < max_opencl_components) {
            _propose_birth();
        }

        // Shuffle batch visit order using the portable, shared-generator version.
        _portable_shuffle(batch_order);

        // Resize/reset per-thread buffers (size may change after a birth move).
        for (int t = 0; t < num_threads; ++t) {
            thread_N[t]       = Eigen::VectorXd::Zero(m_n_components);
            thread_X[t]       = Eigen::MatrixXd::Zero(m_n_components, D);
            thread_XX[t].assign(m_n_components, Eigen::MatrixXd::Zero(D, D));
            thread_pair_ent[t] = Eigen::MatrixXd::Zero(m_n_components, m_n_components);
            thread_entropy[t] = 0.0;
        }
        
        m_global_entropy = 0.0;

        // --- PHASE 2: ADOPTION PASS ---
        for (int b : batch_order) { 
            int start_idx = b * m_batch_size;
            int end_idx   = std::min(start_idx + m_batch_size, static_cast<int>(m_N_total));

            // Subtract the stale contribution of this batch from the globals.
            m_global_N -= m_batch_N.row(b).transpose();
            m_global_X -= m_batch_X[b];
            for (int k = 0; k < m_n_components; ++k) m_global_XX[k] -= m_batch_XX[b][k];
            m_global_entropy_pairs -= m_batch_entropy_pairs[b];

            // Reset per-thread accumulators for this batch.
            for (int t = 0; t < num_threads; ++t) {
                thread_N[t].setZero();
                thread_X[t].setZero();
                for (int k = 0; k < m_n_components; ++k) thread_XX[t][k].setZero();
                thread_pair_ent[t].setZero();
                thread_entropy[t] = 0.0;
            }

            // Pre-compute log-weights and scaled Cholesky factors (single-threaded,
            // same result on every platform).
            Eigen::VectorXd digamma_weight = Eigen::VectorXd::Zero(m_n_components);
            {
                double sum_digamma_b = 0.0;
                for (int k = 0; k < m_n_components; ++k) {
                    double digamma_sum = digamma(m_weight_concentration_1(k) + m_weight_concentration_2(k));
                    double digamma_a   = digamma(m_weight_concentration_1(k));
                    double digamma_b_  = digamma(m_weight_concentration_2(k));
                    digamma_weight(k)  = digamma_a - digamma_sum + sum_digamma_b;
                    sum_digamma_b     += (digamma_b_ - digamma_sum);
                }
            }

            Eigen::VectorXd e_log_det_lambda(m_n_components);
            for (int k = 0; k < m_n_components; ++k) {
                double log_det_chol_k = m_precisions_cholesky[k].diagonal().array().log().sum();
                double digamma_dof    = 0.0;
                for (int i = 0; i < D; ++i)
                    digamma_dof += digamma(0.5 * (m_degrees_of_freedom_param(k) - i));
                e_log_det_lambda(k) = digamma_dof + D * std::log(2.0) + 2.0 * log_det_chol_k;
            }

            std::vector<Eigen::MatrixXd> scaled_cholesky(m_n_components);
            for (int k = 0; k < m_n_components; ++k) {
                scaled_cholesky[k] = m_precisions_cholesky[k]
                                   * std::sqrt(m_degrees_of_freedom_param(k));
            }

            // Parallel E-step: each thread accumulates into its own bucket.
            // The entropy is stored per-thread and reduced sequentially below.
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                
                Eigen::VectorXd log_resp(m_n_components);
                Eigen::VectorXd diff(D);
                Eigen::VectorXd y(D);
                Eigen::VectorXd resp(m_n_components); 
                
                #pragma omp for schedule(static)
                for (int i = start_idx; i < end_idx; ++i) {
                    auto x_i_expr = m_X_cached.row(i); 
                    
                    for (int k = 0; k < m_n_components; ++k) {
                        diff.noalias() = x_i_expr.transpose() - m_means_param.row(k).transpose();
                        y.noalias()    = scaled_cholesky[k].transpose() * diff;
                        
                        double e_log_prob = 0.5 * e_log_det_lambda(k)
                                         - 0.5 * y.squaredNorm() 
                                         - 0.5 * D / std::max(m_mean_precision(k), MIN_N_K)
                                         - 0.5 * D * LOG_2PI;
                        log_resp(k) = e_log_prob + digamma_weight(k);
                    }
                    
                    double max_val = log_resp.maxCoeff();
                    log_resp.array() -= max_val;
                    double sum_exp = log_resp.array().exp().sum();
                    resp = log_resp.array().exp() / sum_exp;
                    
                    thread_N[tid].noalias() += resp;
                    thread_X[tid].noalias() += resp * x_i_expr;
                    
                    for (int k1 = 0; k1 < m_n_components; ++k1) {
                        double r1 = resp(k1);
                        
                        thread_XX[tid][k1].noalias() += r1 * (x_i_expr.transpose() * x_i_expr);
                        
                        if (r1 > 1e-12) {
                            double rl = r1 * std::log(r1);
                            thread_pair_ent[tid](k1, k1) += rl;
                            thread_entropy[tid]          -= rl; 
                        }
                        for (int k2 = k1 + 1; k2 < m_n_components; ++k2) {
                            double r12 = r1 + resp(k2);
                            if (r12 > 1e-12) {
                                double val = r12 * std::log(r12);
                                thread_pair_ent[tid](k1, k2) += val;
                                thread_pair_ent[tid](k2, k1) += val; 
                            }
                        }
                    }
                }
            } // end omp parallel

            // Deterministic sequential reduction in fixed thread-id order.
            // This guarantees the same floating-point sum regardless of
            // how many threads OpenMP used (which varies by machine).
            m_batch_N.row(b).setZero();
            m_batch_X[b].setZero();
            for (int k = 0; k < m_n_components; ++k) m_batch_XX[b][k].setZero();
            m_batch_entropy_pairs[b].setZero();

            double batch_entropy = 0.0;
            for (int t = 0; t < num_threads; ++t) {
                m_batch_N.row(b)          += thread_N[t].transpose();
                m_batch_X[b]              += thread_X[t];
                for (int k = 0; k < m_n_components; ++k)
                    m_batch_XX[b][k]      += thread_XX[t][k];
                m_batch_entropy_pairs[b]  += thread_pair_ent[t];
                batch_entropy             += thread_entropy[t];
            }
            m_global_entropy += batch_entropy;

            m_global_N += m_batch_N.row(b).transpose();
            m_global_X += m_batch_X[b];
            for (int k = 0; k < m_n_components; ++k) m_global_XX[k] += m_batch_XX[b][k];
            m_global_entropy_pairs += m_batch_entropy_pairs[b];

            _update_global_parameters();
        }

        // --- PHASE 3: SUBTRACT S' (birth adoption cleanup) ---
        if (m_has_active_birth) {
            for (int k = 0; k < (int)m_S_prime_N.size(); ++k) {
                int global_k = m_birth_old_K + k;
                m_global_N(global_k)         -= m_S_prime_N(k);
                m_global_X.row(global_k)     -= m_S_prime_X.row(k);
                m_global_XX[global_k]        -= m_S_prime_XX[k];
                
                if (m_global_N(global_k) < 1e-5) {
                    m_global_N(global_k) = 1e-5;
                    m_global_X.row(global_k).setZero();
                    m_global_XX[global_k] = m_covariance_prior * 1e-5;
                }
            }
            m_has_active_birth = false;
            _update_global_parameters();
        }

        _greedy_merge();

        double full_epoch_elbo = _compute_elbo_from_stats(
            m_global_N, m_global_X, m_global_XX, m_global_entropy, m_n_components);
        if (std::abs(full_epoch_elbo - prev_epoch_elbo) / static_cast<double>(m_N_total) < m_tol)
            break;
        prev_epoch_elbo = full_epoch_elbo;
    }

    // --- POPULATE INHERITED MEMBERS ---
    m_mixture_weights.resize(m_n_components);
    double remaining_stick = 1.0;
    for (int t = 0; t < m_n_components; ++t) {
        double expected_v      = m_weight_concentration_1(t)
                               / (m_weight_concentration_1(t) + m_weight_concentration_2(t));
        m_mixture_weights(t)   = expected_v * remaining_stick;
        remaining_stick       *= (1.0 - expected_v); 
    }
    m_mixture_weights /= m_mixture_weights.sum(); 
    
    m_means.resize(m_n_components);
    m_covariances.resize(m_n_components);
    m_degrees_of_freedom.resize(m_n_components);
    
    for (int k = 0; k < m_n_components; ++k) {
        m_means[k]              = m_means_param.row(k).transpose();
        m_degrees_of_freedom[k] = m_degrees_of_freedom_param(k) - D + 1.0;
        double beta_k           = m_mean_precision(k);
        double scale_factor     = (beta_k + 1.0) / (beta_k * m_degrees_of_freedom[k]);
        m_covariances[k]        = m_covariances_param[k] * scale_factor;
    }
}

// ============================================================================
// _propose_birth
// ============================================================================

void MemoizedCAVI::_propose_birth() {
    // Select target component proportional to its soft count.
    // _portable_discrete consumes exactly 1 draw from m_rng.
    int target_k = _portable_discrete(m_global_N.data(), m_n_components);
    int D = m_X_cached.cols();
    
    // --- Pass 1: streaming O(N) collection ---
    double tau        = 0.1;
    int max_N_prime   = 10000; 
    std::vector<int> target_indices;
    target_indices.reserve(max_N_prime);

    std::vector<int> visit_order(m_N_total);
    std::iota(visit_order.begin(), visit_order.end(), 0);
    _portable_shuffle(visit_order);   // portable, consumes (N-1) draws from m_rng

    Eigen::VectorXd digamma_weight = Eigen::VectorXd::Zero(m_n_components);
    {
        double sum_digamma_b = 0.0;
        for (int k = 0; k < m_n_components; ++k) {
            double digamma_sum = digamma(m_weight_concentration_1(k) + m_weight_concentration_2(k));
            digamma_weight(k)  = digamma(m_weight_concentration_1(k)) - digamma_sum + sum_digamma_b;
            sum_digamma_b     += (digamma(m_weight_concentration_2(k)) - digamma_sum);
        }
    }

    Eigen::VectorXd e_log_det_lambda(m_n_components);
    for (int k = 0; k < m_n_components; ++k) {
        double log_det_chol = m_precisions_cholesky[k].diagonal().array().log().sum();
        double digamma_dof  = 0.0;
        for (int i = 0; i < D; ++i)
            digamma_dof += digamma(0.5 * (m_degrees_of_freedom_param(k) - i));
        e_log_det_lambda(k) = digamma_dof + D * std::log(2.0) + 2.0 * log_det_chol;
    }

    std::vector<Eigen::MatrixXd> scaled_cholesky(m_n_components);
    for (int k = 0; k < m_n_components; ++k) {
        scaled_cholesky[k] = m_precisions_cholesky[k]
                           * std::sqrt(m_degrees_of_freedom_param(k));
    }

    Eigen::VectorXd log_resp(m_n_components);
    Eigen::VectorXd diff(D), y(D);

    for (int i : visit_order) {
        auto x_i_expr = m_X_cached.row(i); 
        
        for (int k = 0; k < m_n_components; ++k) {
            diff.noalias() = x_i_expr.transpose() - m_means_param.row(k).transpose();
            y.noalias()    = scaled_cholesky[k].transpose() * diff;
            
            double e_log_prob = 0.5 * e_log_det_lambda(k)
                              - 0.5 * y.squaredNorm() 
                              - 0.5 * D / std::max(m_mean_precision(k), MIN_N_K)
                              - 0.5 * D * LOG_2PI;
            log_resp(k) = e_log_prob + digamma_weight(k);
        }
        
        double max_val          = log_resp.maxCoeff();
        double sum_exp          = (log_resp.array() - max_val).exp().sum();
        double r_nk_target      = std::exp(log_resp(target_k) - max_val) / sum_exp;
        
        if (r_nk_target > tau) {
            target_indices.push_back(i);
            if ((int)target_indices.size() >= max_N_prime) break; 
        }
    }
    
    int N_prime = static_cast<int>(target_indices.size());
    if (N_prime < 50) return; 

    MatrixRowMajor X_sub(N_prime, D);
    for (int i = 0; i < N_prime; ++i) X_sub.row(i) = m_X_cached.row(target_indices[i]);
    
    // --- Pass 2: mini-VI on sub-sample ---
    int K_new = 10;
    
    Eigen::RowVectorXd local_mean_row = X_sub.colwise().mean();
    Eigen::VectorXd    sub_mean_prior = local_mean_row.transpose();
    
    Eigen::MatrixXd centered_sub    = X_sub.rowwise() - local_mean_row;
    double cov_denominator          = std::max(1.0, double(X_sub.rows() - 1)); 
    Eigen::MatrixXd sub_cov_prior   = (centered_sub.transpose() * centered_sub) / cov_denominator;
    sub_cov_prior.diagonal().array() += 1e-6;

    double sub_mean_precision_prior  = 1.0;          
    double sub_dof_prior             = static_cast<double>(D);
    double sub_weight_conc_prior     = 1.0 / K_new;     
    
    // KMeans uses the shared m_rng seed via an integer; pass the next value
    // from the sequence so KMeans seeding is also deterministic.
    // (KMeans constructs its own mt19937 from this int — this is acceptable
    //  because KMeans is single-threaded and its result depends only on this
    //  single integer seed, which is the same on all platforms.)
    std::uniform_int_distribution<uint32_t> seed_draw(0, std::numeric_limits<uint32_t>::max());
    int kmeans_seed = static_cast<int>(seed_draw(m_rng));
    KMeans kmeans(K_new, 50, kmeans_seed);
    Eigen::VectorXi labels = kmeans.fit(X_sub);
    
    Eigen::VectorXd                  N_sub    = Eigen::VectorXd::Zero(K_new);
    Eigen::MatrixXd                  X_sub_sum= Eigen::MatrixXd::Zero(K_new, D);
    std::vector<Eigen::MatrixXd>     XX_sub_sum(K_new, Eigen::MatrixXd::Zero(D, D));

    for (int i = 0; i < N_prime; ++i) {
        int c         = labels(i);
        auto x_i_expr = X_sub.row(i);
        N_sub(c)     += 1.0;
        X_sub_sum.row(c)              += x_i_expr;
        XX_sub_sum[c].noalias()       += x_i_expr.transpose() * x_i_expr;
    }
    
    Eigen::VectorXd weight_conc_1_sub = Eigen::VectorXd::Ones(K_new) + N_sub;
    Eigen::VectorXd weight_conc_2_sub = Eigen::VectorXd::Constant(K_new, sub_weight_conc_prior);
    {
        double sum_nj_init = 0.0;
        for (int k = K_new - 1; k >= 0; --k) {
            weight_conc_2_sub(k) += sum_nj_init;
            sum_nj_init          += N_sub(k);
        }
    }

    Eigen::VectorXd mean_prec_sub = Eigen::VectorXd::Constant(K_new, sub_mean_precision_prior) + N_sub;
    Eigen::VectorXd dof_sub       = Eigen::VectorXd::Constant(K_new, sub_dof_prior) + N_sub;
    Eigen::MatrixXd means_sub(K_new, D);
    std::vector<Eigen::MatrixXd> covs_sub(K_new);
    std::vector<Eigen::MatrixXd> chol_sub(K_new);

    Eigen::VectorXd log_resp_sub(K_new);
    Eigen::VectorXd diff_sub(D), y_sub(D);
    Eigen::VectorXd resp_sub(K_new);

    for (int iter = 0; iter < m_birth_max_iter; ++iter) {
        for (int k = 0; k < K_new; ++k) {
            double Nk          = std::max(N_sub(k), MIN_N_K);
            Eigen::VectorXd x_bar = X_sub_sum.row(k).transpose() / Nk;
            Eigen::MatrixXd S_k   = XX_sub_sum[k] - Nk * (x_bar * x_bar.transpose());
            S_k.diagonal().array() += Nk * m_reg_covar;
            
            Eigen::VectorXd mean_diff = x_bar - sub_mean_prior;
            covs_sub[k] = sub_cov_prior + S_k + 
                (sub_mean_precision_prior * Nk / mean_prec_sub(k))
                * (mean_diff * mean_diff.transpose());
                
            means_sub.row(k) = ((sub_mean_precision_prior * sub_mean_prior
                                 + X_sub_sum.row(k).transpose()) / mean_prec_sub(k)).transpose();
            
            Eigen::LLT<Eigen::MatrixXd> llt(covs_sub[k]);
            if (llt.info() != Eigen::Success) { 
                covs_sub[k] = sub_cov_prior; 
                llt.compute(covs_sub[k]); 
            }
            chol_sub[k] = llt.matrixL().solve(Eigen::MatrixXd::Identity(D, D)).transpose();
        }
        
        N_sub.setZero();
        X_sub_sum.setZero(); 
        for (int k = 0; k < K_new; ++k) XX_sub_sum[k].setZero();

        Eigen::VectorXd d_weight = Eigen::VectorXd::Zero(K_new);
        {
            double sum_digamma_b_sub = 0.0;
            for (int k = 0; k < K_new; ++k) {
                double digamma_sum = digamma(weight_conc_1_sub(k) + weight_conc_2_sub(k));
                d_weight(k)        = digamma(weight_conc_1_sub(k)) - digamma_sum + sum_digamma_b_sub;
                sum_digamma_b_sub += (digamma(weight_conc_2_sub(k)) - digamma_sum);
            }
        }

        Eigen::VectorXd d_lambda(K_new);
        for (int k = 0; k < K_new; ++k) {
            double l_det = chol_sub[k].diagonal().array().log().sum();
            double d_dof = 0.0;
            for (int i = 0; i < D; ++i)
                d_dof += digamma(0.5 * (dof_sub(k) - i));
            d_lambda(k)  = d_dof + D * std::log(2.0) + 2.0 * l_det;
            chol_sub[k] *= std::sqrt(dof_sub(k));
        }

        for (int i = 0; i < N_prime; ++i) {
            auto x_i_expr = X_sub.row(i);
            
            for (int k = 0; k < K_new; ++k) {
                diff_sub.noalias() = x_i_expr.transpose() - means_sub.row(k).transpose();
                y_sub.noalias()    = chol_sub[k].transpose() * diff_sub; 
                
                log_resp_sub(k) = 0.5 * d_lambda(k) - 0.5 * y_sub.squaredNorm() 
                                - 0.5 * D / std::max(mean_prec_sub(k), MIN_N_K)
                                - 0.5 * D * LOG_2PI + d_weight(k);
            }
            double max_val = log_resp_sub.maxCoeff();
            resp_sub       = (log_resp_sub.array() - max_val).exp();
            resp_sub      /= resp_sub.sum();
            
            N_sub                   += resp_sub;
            X_sub_sum.noalias()     += resp_sub * x_i_expr; 
            for (int k = 0; k < K_new; ++k)
                XX_sub_sum[k].noalias() += resp_sub(k) * (x_i_expr.transpose() * x_i_expr);
        }
        
        {
            double sum_nj_update = 0.0;
            for (int k = K_new - 1; k >= 0; --k) {
                weight_conc_1_sub(k) = 1.0 + N_sub(k);
                weight_conc_2_sub(k) = sub_weight_conc_prior + sum_nj_update;
                sum_nj_update       += N_sub(k);
            }
        }

        mean_prec_sub = Eigen::VectorXd::Constant(K_new, sub_mean_precision_prior) + N_sub;
        dof_sub       = Eigen::VectorXd::Constant(K_new, sub_dof_prior)            + N_sub;
    }
    
    // --- Model expansion ---
    int old_K = m_n_components;
    m_n_components += K_new;
    
    m_global_N.conservativeResize(m_n_components);
    m_global_X.conservativeResize(m_n_components, D);
    for (int c = 0; c < K_new; ++c) m_global_XX.push_back(Eigen::MatrixXd::Zero(D, D));
    
    m_global_entropy_pairs.conservativeResize(m_n_components, m_n_components);
    m_global_entropy_pairs.bottomRows(K_new).setZero();
    m_global_entropy_pairs.rightCols(K_new).setZero();
    
    Eigen::MatrixXd new_batch_N = Eigen::MatrixXd::Zero(m_B, m_n_components);
    new_batch_N.leftCols(old_K) = m_batch_N;
    m_batch_N = new_batch_N;

    for (int b = 0; b < m_B; ++b) {
        Eigen::MatrixXd new_batch_X = Eigen::MatrixXd::Zero(m_n_components, D);
        new_batch_X.topRows(old_K) = m_batch_X[b];
        m_batch_X[b] = new_batch_X;
        
        for (int c = 0; c < K_new; ++c)
            m_batch_XX[b].push_back(Eigen::MatrixXd::Zero(D, D));
        
        m_batch_entropy_pairs[b].conservativeResize(m_n_components, m_n_components);
        m_batch_entropy_pairs[b].bottomRows(K_new).setZero();
        m_batch_entropy_pairs[b].rightCols(K_new).setZero();
    }
    
    m_weight_concentration_1.conservativeResize(m_n_components); 
    m_weight_concentration_2.conservativeResize(m_n_components); 
    m_mean_precision.conservativeResize(m_n_components);       
    m_means_param.conservativeResize(m_n_components, D);          
    m_degrees_of_freedom_param.conservativeResize(m_n_components); 
    m_covariances_param.resize(m_n_components);   
    m_precisions_cholesky.resize(m_n_components); 
    
    // Prepare S' for the adoption pass.
    m_has_active_birth = true;
    m_birth_old_K      = old_K;
    m_S_prime_N        = N_sub;
    m_S_prime_X        = X_sub_sum;
    m_S_prime_XX       = XX_sub_sum;

    for (int k = 0; k < K_new; ++k) {
        int idx              = old_K + k;
        m_global_N(idx)      = N_sub(k);
        m_global_X.row(idx)  = X_sub_sum.row(k);
        m_global_XX[idx]     = XX_sub_sum[k];
    }
    
    _update_global_parameters(); 
}

// ============================================================================
// _greedy_merge
// ============================================================================

void MemoizedCAVI::_greedy_merge() {
    bool merged_any = true;
    std::vector<bool> used(m_n_components, false);
    int D = m_X_cached.cols();

    auto log_marginal_likelihood = [&](double Nk,
                                       const Eigen::RowVectorXd& Xk,
                                       const Eigen::MatrixXd& XXk) -> double {
        if (Nk < 1e-9) return 0.0;

        double beta_n = m_mean_precision_prior + Nk;
        double nu_n   = m_degrees_of_freedom_prior + Nk;
        
        Eigen::VectorXd x_bar = Xk.transpose() / Nk;
        Eigen::MatrixXd S_k   = XXk - Nk * (x_bar * x_bar.transpose());
        S_k.diagonal().array() += Nk * m_reg_covar; 
        
        Eigen::VectorXd mean_diff = x_bar - m_mean_prior;
        Eigen::MatrixXd V_n = m_covariance_prior + S_k + 
            (m_mean_precision_prior * Nk / beta_n) * (mean_diff * mean_diff.transpose());
            
        Eigen::LLT<Eigen::MatrixXd> llt_Vn(V_n);
        if (llt_Vn.info() != Eigen::Success) return -1e18; 
        double log_det_Vn = 2.0 * llt_Vn.matrixLLT().diagonal().array().log().sum();
        
        Eigen::LLT<Eigen::MatrixXd> llt_V0(m_covariance_prior);
        double log_det_V0 = 2.0 * llt_V0.matrixLLT().diagonal().array().log().sum();

        double log_gamma_diff = 0.0;
        for (int i = 0; i < D; ++i) {
            log_gamma_diff += std::lgamma(0.5 * (nu_n - i))
                            - std::lgamma(0.5 * (m_degrees_of_freedom_prior - i));
        }
        
        double log_Z_diff = log_gamma_diff 
                          + 0.5 * D * (nu_n                      * std::log(2.0)
                                     - m_degrees_of_freedom_prior * std::log(2.0))
                          - 0.5 * D * (std::log(beta_n) - std::log(m_mean_precision_prior))
                          - 0.5 * nu_n                      * log_det_Vn 
                          + 0.5 * m_degrees_of_freedom_prior * log_det_V0;
                        
        return log_Z_diff - 0.5 * Nk * D * std::log(2.0 * util::pi<double>);
    };

    while (merged_any) {
        merged_any = false;
        double current_elbo = _compute_elbo_from_stats(
            m_global_N, m_global_X, m_global_XX, m_global_entropy, m_n_components);
        
        // Full state backup.
        auto backup_N         = m_global_N;
        auto backup_X         = m_global_X;
        auto backup_XX        = m_global_XX;
        auto backup_ent_pairs = m_global_entropy_pairs;
        auto backup_wc1       = m_weight_concentration_1;
        auto backup_wc2       = m_weight_concentration_2;
        auto backup_mean_prec = m_mean_precision;
        auto backup_means     = m_means_param;
        auto backup_dof       = m_degrees_of_freedom_param;
        auto backup_covs      = m_covariances_param;
        auto backup_chol      = m_precisions_cholesky;
        int  old_comps        = m_n_components;

        int patience = 10; 
        while (patience > 0 && !merged_any) {
            std::vector<int> valid_comps;
            for (int k = 0; k < m_n_components; ++k)
                if (!used[k] && m_global_N(k) >= 1.0) valid_comps.push_back(k);
            if ((int)valid_comps.size() < 2) break; 

            // Select k_a uniformly from valid components.
            // _portable_discrete with uniform weights is just a uniform draw.
            {
                std::uniform_int_distribution<int> dis(0, (int)valid_comps.size() - 1);
                int k_a = valid_comps[dis(m_rng)];

                Eigen::VectorXd log_ratios = Eigen::VectorXd::Constant(m_n_components, -1e18); 
                double log_m_a = log_marginal_likelihood(
                    m_global_N(k_a), m_global_X.row(k_a), m_global_XX[k_a]);

                for (int k_b : valid_comps) {
                    if (k_a == k_b) continue;
                    double log_m_b = log_marginal_likelihood(
                        m_global_N(k_b), m_global_X.row(k_b), m_global_XX[k_b]);
                    
                    double n_ab             = m_global_N(k_a)    + m_global_N(k_b);
                    Eigen::RowVectorXd x_ab = m_global_X.row(k_a) + m_global_X.row(k_b);
                    Eigen::MatrixXd   xx_ab = m_global_XX[k_a]   + m_global_XX[k_b];
                    
                    double log_m_ab     = log_marginal_likelihood(n_ab, x_ab, xx_ab);
                    log_ratios(k_b)     = log_m_ab - (log_m_a + log_m_b);
                }
                
                // Build probability weights and sample k_b using the portable sampler.
                double max_log = log_ratios.maxCoeff();
                Eigen::VectorXd probs = (log_ratios.array() - max_log).exp();
                for (int k = 0; k < m_n_components; ++k)
                    if (log_ratios(k) < -1e17) probs(k) = 0.0;

                // _portable_discrete consumes exactly 1 draw from m_rng.
                int k_b = _portable_discrete(probs.data(), m_n_components);
            
                int keep_k  = std::min(k_a, k_b);
                int drop_k  = std::max(k_a, k_b);
                int last_idx = m_n_components - 1;

                m_global_N(keep_k)         += m_global_N(drop_k);
                m_global_X.row(keep_k)     += m_global_X.row(drop_k);
                m_global_XX[keep_k]        += m_global_XX[drop_k];

                double prop_entropy = m_global_entropy 
                                    + m_global_entropy_pairs(keep_k, keep_k) 
                                    + m_global_entropy_pairs(drop_k, drop_k) 
                                    - m_global_entropy_pairs(keep_k, drop_k);

                m_global_entropy_pairs(keep_k, keep_k) = m_global_entropy_pairs(keep_k, drop_k);

                if (drop_k != last_idx) {
                    m_global_N(drop_k)     = m_global_N(last_idx);
                    m_global_X.row(drop_k) = m_global_X.row(last_idx);
                    m_global_XX[drop_k]    = m_global_XX[last_idx];
                    m_global_entropy_pairs.row(drop_k) = m_global_entropy_pairs.row(last_idx).eval();
                    m_global_entropy_pairs.col(drop_k) = m_global_entropy_pairs.col(last_idx).eval();
                }

                m_n_components = last_idx;
                m_global_N.conservativeResize(m_n_components);
                m_global_X.conservativeResize(m_n_components, D);
                m_global_XX.pop_back();
                m_global_entropy_pairs.conservativeResize(m_n_components, m_n_components);
                
                m_weight_concentration_1.conservativeResize(m_n_components);
                m_weight_concentration_2.conservativeResize(m_n_components);
                m_mean_precision.conservativeResize(m_n_components);
                m_means_param.conservativeResize(m_n_components, D);
                m_degrees_of_freedom_param.conservativeResize(m_n_components);
                m_covariances_param.resize(m_n_components);

                _update_global_parameters();
                
                double prop_elbo = _compute_elbo_from_stats(
                    m_global_N, m_global_X, m_global_XX, prop_entropy, m_n_components);

                if (prop_elbo > current_elbo) {
                    m_global_entropy = prop_entropy;

                    for (int b = 0; b < m_B; ++b) {
                        m_batch_N(b, keep_k) += m_batch_N(b, drop_k);
                        m_batch_X[b].row(keep_k) += m_batch_X[b].row(drop_k);
                        m_batch_XX[b][keep_k]    += m_batch_XX[b][drop_k];
                        
                        m_batch_entropy_pairs[b](keep_k, keep_k)
                            = m_batch_entropy_pairs[b](keep_k, drop_k);

                        if (drop_k != last_idx) {
                            m_batch_N(b, drop_k)         = m_batch_N(b, last_idx);
                            m_batch_X[b].row(drop_k)     = m_batch_X[b].row(last_idx);
                            m_batch_XX[b][drop_k]        = m_batch_XX[b][last_idx];
                            m_batch_entropy_pairs[b].row(drop_k)
                                = m_batch_entropy_pairs[b].row(last_idx).eval();
                            m_batch_entropy_pairs[b].col(drop_k)
                                = m_batch_entropy_pairs[b].col(last_idx).eval();
                        }
                        
                        m_batch_XX[b].pop_back();
                        m_batch_entropy_pairs[b].conservativeResize(m_n_components, m_n_components);
                    }

                    m_batch_N = m_batch_N.leftCols(m_n_components).eval();
                    for (int b = 0; b < m_B; ++b)
                        m_batch_X[b] = m_batch_X[b].topRows(m_n_components).eval();
                    
                    used.resize(m_n_components, false);
                    used[keep_k] = true;
                    merged_any   = true;
                } else {
                    // Restore full state.
                    m_n_components             = old_comps;
                    m_global_N                 = backup_N;
                    m_global_X                 = backup_X;
                    m_global_XX                = backup_XX;
                    m_global_entropy_pairs     = backup_ent_pairs;
                    m_weight_concentration_1   = backup_wc1;
                    m_weight_concentration_2   = backup_wc2;
                    m_mean_precision           = backup_mean_prec;
                    m_means_param              = backup_means;
                    m_degrees_of_freedom_param = backup_dof;
                    m_covariances_param        = backup_covs;
                    m_precisions_cholesky      = backup_chol;
                    
                    patience--;
                }
            }
        }
    }
}

// ============================================================================
// _update_global_parameters
// ============================================================================

void MemoizedCAVI::_update_global_parameters() {
    int D = m_global_X.cols();

    double sum_nj = 0.0;
    for (int k = m_n_components - 1; k >= 0; --k) {
        m_weight_concentration_1(k) = 1.0 + m_global_N(k);
        m_weight_concentration_2(k) = m_weight_concentration_prior + sum_nj;
        sum_nj                     += m_global_N(k);
    }

    m_mean_precision           = Eigen::VectorXd::Constant(m_n_components, m_mean_precision_prior)
                               + m_global_N;
    m_degrees_of_freedom_param = Eigen::VectorXd::Constant(m_n_components, m_degrees_of_freedom_prior)
                               + m_global_N;

    for (int k = 0; k < m_n_components; ++k) {
        double Nk         = std::max(m_global_N(k), MIN_N_K);
        Eigen::VectorXd x_bar = m_global_X.row(k).transpose() / Nk;
        
        Eigen::MatrixXd S_k = m_global_XX[k] - Nk * (x_bar * x_bar.transpose());
        S_k.diagonal().array() += Nk * m_reg_covar;

        Eigen::VectorXd mean_diff = x_bar - m_mean_prior;
        m_covariances_param[k] = m_covariance_prior + S_k + 
            (m_mean_precision_prior * Nk / m_mean_precision(k))
            * (mean_diff * mean_diff.transpose());

        m_means_param.row(k) = (m_mean_precision_prior * m_mean_prior
                                + m_global_X.row(k).transpose()) / m_mean_precision(k);
    }
    
    _update_precisions_cholesky();
}

// ============================================================================
// _update_precisions_cholesky
// ============================================================================

void MemoizedCAVI::_update_precisions_cholesky() {
    m_precisions_cholesky.resize(m_n_components);
    int D = m_global_X.cols();
    Eigen::MatrixXd I = Eigen::MatrixXd::Identity(D, D); 
    
    for (int k = 0; k < m_n_components; ++k) {
        Eigen::LLT<Eigen::MatrixXd> llt(m_covariances_param[k]);
        
        double current_jitter    = 1e-6;
        Eigen::MatrixXd cov_copy = m_covariances_param[k];
        
        while (llt.info() != Eigen::Success && current_jitter < 1.0) {
            cov_copy = m_covariances_param[k];
            cov_copy.diagonal().array() += current_jitter;
            llt.compute(cov_copy);
            current_jitter *= 10.0;
        }
        
        if (llt.info() != Eigen::Success) {
            cov_copy = m_covariance_prior;
            llt.compute(cov_copy);
        }
        
        m_covariances_param[k]   = cov_copy;
        m_precisions_cholesky[k] = llt.matrixL().solve(I).transpose();
    }
}

// ============================================================================
// _compute_elbo_from_stats
// ============================================================================

double MemoizedCAVI::_compute_elbo_from_stats(
        const Eigen::VectorXd& N_k,
        const Eigen::MatrixXd& X_k, 
        const std::vector<Eigen::MatrixXd>& XX_k,
        double sum_r_log_r, int K) {

    double elbo = sum_r_log_r;
    int D = X_k.cols();

    Eigen::LLT<Eigen::MatrixXd> llt_W0(m_covariance_prior);
    double log_det_W0_inv = 2.0 * llt_W0.matrixLLT().diagonal().array().log().sum();

    auto log_wishart_Z = [D](double nu, double log_det_W) -> double {
        double val = 0.5 * nu * D * std::log(2.0) + 0.5 * nu * log_det_W;
        for (int i = 0; i < D; ++i) val += std::lgamma(0.5 * (nu - i));
        return val;
    };
    
    double log_Z0 = log_wishart_Z(m_degrees_of_freedom_prior, -log_det_W0_inv);

    double prior_a     = 1.0;
    double prior_b     = m_weight_concentration_prior;
    double log_beta_p  = std::lgamma(prior_a) + std::lgamma(prior_b)
                       - std::lgamma(prior_a + prior_b);

    double sum_digamma_b = 0.0;
    
    Eigen::MatrixXd diff_XX(D, D);

    for (int k = 0; k < K; ++k) {
        double digamma_sum   = digamma(m_weight_concentration_1(k) + m_weight_concentration_2(k));
        double digamma_a     = digamma(m_weight_concentration_1(k));
        double digamma_b_val = digamma(m_weight_concentration_2(k));
        
        double digamma_weight_k = digamma_a - digamma_sum + sum_digamma_b;
        sum_digamma_b          += (digamma_b_val - digamma_sum);
        
        elbo += N_k(k) * digamma_weight_k;
        
        double Nk = std::max(N_k(k), MIN_N_K);
        
        double digamma_dof = 0.0;
        for (int i = 0; i < D; ++i)
            digamma_dof += digamma(0.5 * (m_degrees_of_freedom_param(k) - i));
        
        double log_det_chol_Wk  = m_precisions_cholesky[k].diagonal().array().log().sum();
        double e_log_det_lambda = digamma_dof + D * std::log(2.0) + 2.0 * log_det_chol_Wk;
        double log_det_Wk       = 2.0 * log_det_chol_Wk;

        Eigen::MatrixXd W_k_mat = m_precisions_cholesky[k] * m_precisions_cholesky[k].transpose();
        Eigen::VectorXd mu      = m_means_param.row(k).transpose();
        Eigen::VectorXd sum_x   = X_k.row(k).transpose();
        
        diff_XX  = XX_k[k];
        diff_XX.noalias() -= sum_x * mu.transpose();
        diff_XX.noalias() -= mu * sum_x.transpose();
        diff_XX.noalias() += Nk * (mu * mu.transpose());
        
        double expected_mahalanobis = m_degrees_of_freedom_param(k)
                                    * (W_k_mat.array() * diff_XX.array()).sum();
        
        elbo += 0.5 * Nk * e_log_det_lambda
              - 0.5 * Nk * D * LOG_2PI 
              - 0.5 * Nk * D / m_mean_precision(k)
              - 0.5 * expected_mahalanobis;

        double a          = m_weight_concentration_1(k);
        double b          = m_weight_concentration_2(k);
        double log_beta_q = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
        
        double kl_v = log_beta_q - log_beta_p 
                    + (a - prior_a) * (digamma_a   - digamma_sum) 
                    + (b - prior_b) * (digamma_b_val - digamma_sum);
        elbo -= kl_v;

        double trace_term       = (m_covariance_prior.array() * W_k_mat.array()).sum();
        Eigen::VectorXd diff_mu = mu - m_mean_prior;
        double quad_form        = diff_mu.dot(W_k_mat * diff_mu);

        double log_Zk = log_wishart_Z(m_degrees_of_freedom_param(k), log_det_Wk);

        double kl_wishart = 0.5 * m_degrees_of_freedom_param(k) * (trace_term - D) 
                          - log_Zk + log_Z0 
                          + 0.5 * (m_degrees_of_freedom_param(k) - m_degrees_of_freedom_prior)
                          * e_log_det_lambda;

        double kl_normal = 0.5 * D * (m_mean_precision_prior / m_mean_precision(k)
                                      - 1.0
                                      - std::log(m_mean_precision_prior / m_mean_precision(k)))
                         + 0.5 * m_mean_precision_prior * m_degrees_of_freedom_param(k) * quad_form;
                         
        elbo -= (kl_wishart + kl_normal);
    }

    return elbo;
}

// ============================================================================
// _initialize_parameters
// ============================================================================

void MemoizedCAVI::_initialize_parameters(const MatrixRowMajor& X) {
    int init_size = std::min<int>(
        static_cast<int>(X.rows()),
        std::max<int>(m_batch_size, 20000));
    MatrixRowMajor X_init = X.topRows(init_size);

    // Draw a KMeans seed from the shared generator so initialisation is
    // reproducible and its draw is accounted for in the global sequence.
    std::uniform_int_distribution<uint32_t> seed_draw(0, std::numeric_limits<uint32_t>::max());
    int kmeans_seed = static_cast<int>(seed_draw(m_rng));

    KMeans kmeans(m_n_components, 100, kmeans_seed);
    Eigen::VectorXi labels = kmeans.fit(X_init);

    for (int i = 0; i < init_size; ++i) {
        int k             = labels(i);
        int b             = i / m_batch_size; 
        Eigen::VectorXd x_i = X_init.row(i).transpose();
        
        m_batch_N(b, k)           += 1.0;
        m_batch_X[b].row(k)       += x_i.transpose();
        m_batch_XX[b][k]          += (x_i * x_i.transpose());
        
        m_global_N(k)             += 1.0;
        m_global_X.row(k)         += x_i.transpose();
        m_global_XX[k]            += (x_i * x_i.transpose());
    }

    m_weight_concentration_1.resize(m_n_components);
    m_weight_concentration_2.resize(m_n_components);
    m_covariances_param.resize(m_n_components);
    m_means_param.resize(m_n_components, X.cols());
    m_precisions_cholesky.resize(m_n_components); 

    _update_global_parameters();
}

// ============================================================================
// Serialisation
// ============================================================================

pybind11::tuple MemoizedCAVI::__getstate__() const {
    return pybind11::make_tuple(
        m_n_components, m_batch_size, m_tol, m_reg_covar, m_max_iter, m_n_init, 
        m_random_state, m_birth_freq, m_birth_max_iter,
        m_B, m_N_total,                                                          // 9, 10
        m_global_N, m_global_X, m_global_XX, m_global_entropy_pairs, m_global_entropy, // 11-15
        m_batch_N, m_batch_X, m_batch_XX, m_batch_entropy_pairs,                 // 16-19
        m_weight_concentration_1, m_weight_concentration_2,                      // 20, 21
        m_mean_precision, m_means_param,                                         // 22, 23
        m_degrees_of_freedom_param, m_covariances_param, m_precisions_cholesky,  // 24-26
        m_covariance_prior,                                                       // 27
        m_mixture_weights, m_means, m_covariances, m_degrees_of_freedom          // 28-31
    );
}

MemoizedCAVI MemoizedCAVI::__setstate__(pybind11::tuple t) {
    if (t.size() != 32) throw std::runtime_error("Invalid state for MemoizedCAVI!");
    
    MemoizedCAVI cavi(
        t[0].cast<int>(),    // n_components
        t[1].cast<int>(),    // batch_size
        t[2].cast<double>(), // tol
        t[3].cast<double>(), // reg_covar
        t[4].cast<int>(),    // max_iter
        t[5].cast<int>(),    // n_init
        t[7].cast<int>(),    // birth_freq
        t[8].cast<int>(),    // birth_max_iter
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, 
        t[27].cast<Eigen::MatrixXd>(), // covariance_prior
        t[6].cast<int>()     // random_state
    );
    
    cavi.m_B       = t[9].cast<int>();
    cavi.m_N_total = t[10].cast<size_t>();
    
    cavi.m_global_N             = t[11].cast<Eigen::VectorXd>();
    cavi.m_global_X             = t[12].cast<Eigen::MatrixXd>();
    cavi.m_global_XX            = t[13].cast<std::vector<Eigen::MatrixXd>>();
    cavi.m_global_entropy_pairs = t[14].cast<Eigen::MatrixXd>();
    cavi.m_global_entropy       = t[15].cast<double>();
    
    cavi.m_batch_N              = t[16].cast<Eigen::MatrixXd>();
    cavi.m_batch_X              = t[17].cast<std::vector<Eigen::MatrixXd>>();
    cavi.m_batch_XX             = t[18].cast<std::vector<std::vector<Eigen::MatrixXd>>>();
    cavi.m_batch_entropy_pairs  = t[19].cast<std::vector<Eigen::MatrixXd>>();

    cavi.m_weight_concentration_1  = t[20].cast<Eigen::VectorXd>();
    cavi.m_weight_concentration_2  = t[21].cast<Eigen::VectorXd>();
    cavi.m_mean_precision          = t[22].cast<Eigen::VectorXd>();
    cavi.m_means_param             = t[23].cast<Eigen::MatrixXd>();
    cavi.m_degrees_of_freedom_param= t[24].cast<Eigen::VectorXd>();
    cavi.m_covariances_param       = t[25].cast<std::vector<Eigen::MatrixXd>>();
    cavi.m_precisions_cholesky     = t[26].cast<std::vector<Eigen::MatrixXd>>();
    
    cavi.m_mixture_weights   = t[28].cast<Eigen::VectorXd>();
    cavi.m_means             = t[29].cast<std::vector<Eigen::VectorXd>>();
    cavi.m_covariances       = t[30].cast<std::vector<Eigen::MatrixXd>>();
    cavi.m_degrees_of_freedom= t[31].cast<std::vector<double>>();
    
    return cavi;
}

}  // namespace dpm

