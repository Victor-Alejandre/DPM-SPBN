#ifndef PYBNESIAN_DPM_CAVI_HPP
#define PYBNESIAN_DPM_CAVI_HPP

#include <dataset/dataset.hpp>
#include <opencl/opencl_config.hpp>
#include <dpm/InferenceMethod.hpp>
#include <Eigen/Dense>
#include <random>
#include <limits>
#include <vector>
#include <algorithm>
#include <numeric>
#include <optional>
#include <boost/math/special_functions/digamma.hpp>
#include <cmath>
#include <util/math_constants.hpp>
using dataset::DataFrame;
using boost::math::digamma;

namespace dpm {

struct UnivariateGML {
    template <typename ArrowType>
    static void execute_logl_gm(const cl::Buffer& training_vec,
                            const unsigned int training_rows,
                            const cl::Buffer& test_mat,
                            const unsigned int test_physical_rows,
                            const unsigned int test_offset,
                            const unsigned int test_length,
                            const unsigned int matrices_cols,
                            const cl::Buffer& cholesky,
                            const cl::Buffer& lognorm_const,
                            cl::Buffer& tmp_mat,   // unused in univariate
                            cl::Buffer& output_mat,
                            const double degrees_of_freedom,
                            const double mean_precision,
                            const double digamma_sum,
                            const cl::Buffer& m_weights);

};

template <typename ArrowType>
void UnivariateGML::execute_logl_gm(const cl::Buffer& training_vec,
                            const unsigned int training_rows,
                            const cl::Buffer& test_mat,
                            const unsigned int test_physical_rows,
                            const unsigned int test_offset,
                            const unsigned int test_length,
                            const unsigned int matrices_cols,
                            const cl::Buffer& cholesky,       // actually holds σ_k
                            const cl::Buffer& lognorm_const,  // actually holds lognorm factors
                            cl::Buffer& tmp_mat,   // unused in univariate
                            cl::Buffer& output_mat,
                            const double degrees_of_freedom,
                            const double mean_precision,
                            const double digamma_sum,
                            const cl::Buffer& m_weights) 
{
    auto& opencl = OpenCLConfig::get();

    // 1. Compute Bayesian-t log-likelihoods (column-major indexing)
    auto& k_logl_values_1d_mat = opencl.kernel(
        OpenCL_kernel_traits<ArrowType>::logl_values_1d_mat_cavi_bayesian);

    // Order MUST match the kernel definition
    k_logl_values_1d_mat.setArg(0, training_vec);      // means μ_k
    k_logl_values_1d_mat.setArg(1, training_rows);     // num_components
    k_logl_values_1d_mat.setArg(2, test_mat);          // test samples
    k_logl_values_1d_mat.setArg(3, test_length);       // current chunk size
    k_logl_values_1d_mat.setArg(4, test_offset);       // offset into test data
    k_logl_values_1d_mat.setArg(5, cholesky);          // σ_k
    k_logl_values_1d_mat.setArg(6, lognorm_const);     // -0.5 log(2πσ²)
    k_logl_values_1d_mat.setArg(7, degrees_of_freedom);// ν
    k_logl_values_1d_mat.setArg(8, mean_precision);    // β
    k_logl_values_1d_mat.setArg(9, digamma_sum);       // digamma term
    k_logl_values_1d_mat.setArg(10, output_mat);       // result

    auto& queue = opencl.queue();
    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_logl_values_1d_mat, cl::NullRange,
        cl::NDRange(training_rows * test_length), cl::NullRange));

    // 2. Add weights to each component (column-major indexing)
    auto& k_add_weights = opencl.kernel(
        OpenCL_kernel_traits<ArrowType>::add_weights_per_component);

    k_add_weights.setArg(0, output_mat);
    k_add_weights.setArg(1, m_weights);
    k_add_weights.setArg(2, training_rows); // num_components
    k_add_weights.setArg(3, test_length);   // rows per component

    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_add_weights, cl::NullRange,
        cl::NDRange(training_rows * test_length), cl::NullRange));
}


struct MultivariateGML {
    template <typename ArrowType>
    static void execute_logl_gm(const cl::Buffer& training_vec,
                                       const unsigned int training_rows,     // = num_components
                                       const cl::Buffer& test_mat,
                                       const unsigned int test_physical_rows,
                                       const unsigned int test_offset,
                                       const unsigned int test_length,       // = num_rows per component
                                       const unsigned int matrices_cols,     // = d (features)
                                       const cl::Buffer& cholesky,
                                       const cl::Buffer& lognorm_const,
                                       cl::Buffer& tmp_mat,
                                       cl::Buffer& output_mat,
                                       // NEW args:
                                       const double degrees_of_freedom,      // ν (scalar)
                                       const double mean_precision,          // β (scalar)
                                       const double digamma_sum,             // S_psi (scalar)
                                       const cl::Buffer& m_weights);


};

template <typename ArrowType>
void MultivariateGML::execute_logl_gm(const cl::Buffer& training_vec,
                                       const unsigned int training_rows,     // = num_components
                                       const cl::Buffer& test_mat,
                                       const unsigned int test_physical_rows,
                                       const unsigned int test_offset,
                                       const unsigned int test_length,       // = num_rows per component
                                       const unsigned int matrices_cols,     // = d (features)
                                       const cl::Buffer& cholesky,
                                       const cl::Buffer& lognorm_const,
                                       cl::Buffer& tmp_mat,
                                       cl::Buffer& output_mat,
                                       // NEW args:
                                       const double degrees_of_freedom,      // ν (scalar)
                                       const double mean_precision,          // β (scalar)
                                       const double digamma_sum,             // S_psi (scalar)
                                       const cl::Buffer& m_weights)          // [num_components]
{
    auto& opencl = OpenCLConfig::get();
    using CType = typename ArrowType::c_type;
    // Kernels used in your existing pipeline
    auto& k_substract = opencl.kernel(OpenCL_kernel_traits<ArrowType>::substract_dpm);

    k_substract.setArg(0, training_vec);          // training_matrix
    k_substract.setArg(1, training_rows);         // training_physical_rows
    k_substract.setArg(2, 0u);                    // training_offset (always 0)
    k_substract.setArg(3, training_rows);         // training_rows (= #components)

    k_substract.setArg(4, test_mat);              // test_matrix
    k_substract.setArg(5, test_physical_rows);    // total dataset rows
    k_substract.setArg(6, test_offset);           // chunk start offset
    k_substract.setArg(7, test_length);           // rows in this chunk

    k_substract.setArg(8, matrices_cols);         // n_features (d)
    k_substract.setArg(9, tmp_mat);               // res buffer

    auto& k_solve = opencl.kernel(OpenCL_kernel_traits<ArrowType>::solve_dpm);
    k_solve.setArg(0, tmp_mat);
    k_solve.setArg(1, training_rows * test_length);
    k_solve.setArg(2, matrices_cols);
    k_solve.setArg(3, cholesky);
    k_solve.setArg(4, training_rows); // num_components
    k_solve.setArg(5, test_length);   // num_tests

    auto& k_square = opencl.kernel(OpenCL_kernel_traits<ArrowType>::square);
    k_square.setArg(0, tmp_mat);

    auto& k_logl_values_mat =
        opencl.kernel(OpenCL_kernel_traits<ArrowType>::logl_values_mat_row_dpm);
    k_logl_values_mat.setArg(0, tmp_mat);               // square_data
    k_logl_values_mat.setArg(1, matrices_cols);         // number of features
    k_logl_values_mat.setArg(2, output_mat);            // sol_mat (column-major)
    k_logl_values_mat.setArg(3, training_rows);         // num_components (columns)
    k_logl_values_mat.setArg(4, test_length);           // current chunk size (rows)
    k_logl_values_mat.setArg(5, test_offset);           // offset
    k_logl_values_mat.setArg(6, test_physical_rows);    // total physical test rows
    k_logl_values_mat.setArg(7, lognorm_const);

    auto& queue = opencl.queue();

    // Execute your existing Gaussian pipeline
    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_substract, cl::NullRange,
        cl::NDRange(training_rows * matrices_cols * test_length), cl::NullRange));

    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_solve, cl::NullRange,
        cl::NDRange(training_rows * test_length), cl::NullRange));

    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_square, cl::NullRange,
        cl::NDRange(training_rows * matrices_cols * test_length), cl::NullRange));

    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_logl_values_mat, cl::NullRange,
        cl::NDRange(training_rows * test_length), cl::NullRange));

    // -------- NEW: Add Student-t adjustment + per-component weights --------

    // Compute Δt on host (preferred)
    const double d = static_cast<double>(matrices_cols);
    const double t_delta = -0.5 * d * std::log(degrees_of_freedom)
                         + 0.5 * (d * std::log(2.0) + digamma_sum - d / mean_precision);

    // Launch kernel that adds Δt (same for all entries) and weights per component
    auto& k_add_t_and_weights =
        opencl.kernel(OpenCL_kernel_traits<ArrowType>::add_t_adjust_and_weights);

    k_add_t_and_weights.setArg(0, output_mat);          // column-major matrix
    k_add_t_and_weights.setArg(1, m_weights);           // [num_components]
    k_add_t_and_weights.setArg(2, training_rows);       // num_components
    k_add_t_and_weights.setArg(3, test_length);         // num_rows
    k_add_t_and_weights.setArg(4, static_cast<CType>(t_delta));

    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_add_t_and_weights, cl::NullRange,
        cl::NDRange(training_rows * test_length), cl::NullRange));
}



class CAVI : public InferenceMethod {
public:
    CAVI(
        int n_components = 10,
        double tol = 0.001,
        double reg_covar = 1e-6,
        int max_iter = 1000,
        int n_init = 1,
        std::optional<double> weight_concentration_prior = std::nullopt,
        std::optional<double> mean_precision_prior = std::nullopt,
        std::optional<Eigen::VectorXd> mean_prior = std::nullopt,
        std::optional<double> degrees_of_freedom_prior = std::nullopt,
        std::optional<Eigen::MatrixXd> covariance_prior = std::nullopt,
        int random_state = 0,
        std::shared_ptr<arrow::DataType> training_type = nullptr
    )
        : m_n_components(n_components),
          m_tol(tol),
          m_reg_covar(reg_covar),
          m_max_iter(max_iter),
          m_n_init(n_init),
          m_weight_concentration_prior(weight_concentration_prior),
          m_mean_precision_prior(mean_precision_prior),
          m_mean_prior(mean_prior),
          m_degrees_of_freedom_prior(degrees_of_freedom_prior),
          m_covariance_prior(covariance_prior),
          m_random_state(random_state),
          m_training_type(training_type)
    {}

    void init_param(int random_state, const DataFrame& df);

    ~CAVI() override = default;
    void infer(const DataFrame& df, const std::vector<std::string>& variables) override;


    std::string ToString() const override { return "CAVI"; }
    pybind11::tuple __getstate__() const override { return pybind11::make_tuple(); }
    static std::shared_ptr<CAVI> __setstate__(pybind11::tuple&) { return std::make_shared<CAVI>(); }

private:
    template <typename ArrowType>
    void _infer(const DataFrame& df);
    // NOTE: this declaration now matches the implementation below (includes buffers)
    template <typename ArrowType>
    void _init_param(int random_state, const DataFrame& df);

    template <typename ArrowType, bool contains_null>
    cl::Buffer _copy_training_data(const DataFrame& df, const std::vector<std::string>& variables) const;
    cl::Buffer _copy_training_data(const DataFrame& df, const std::vector<std::string>& variables) const;

    int m_n_components;
    double m_tol;
    double m_reg_covar;
    int m_max_iter;
    int m_n_init;
    std::optional<double> m_weight_concentration_prior;
    std::optional<double> m_mean_precision_prior;
    std::optional<Eigen::VectorXd> m_mean_prior;
    std::optional<double> m_degrees_of_freedom_prior;
    std::optional<Eigen::MatrixXd> m_covariance_prior;
    int m_random_state;
    std::shared_ptr<arrow::DataType> m_training_type;
    std::vector<std::string> m_variables;

    // OpenCL buffers for training data and k-means results
    cl::Buffer m_training_data;
    cl::Buffer m_means_buffer;
    cl::Buffer m_Cholesky_buffer;
    cl::Buffer m_weights_buffer;
    cl::Buffer m_responsibilities_buffer;
    cl::Buffer m_lognorm_consts_buffer;
    std::vector<double> m_alpha; // size K
    std::vector<double> m_beta; 
};


// ---------------- KMeans template ----------------
template <typename ArrowType, bool contains_null = false>
struct KMeans {
    using CType = typename ArrowType::c_type;  // float or double depending on ArrowType

    int n_clusters;
    int max_iter;
    int random_state;
    std::vector<std::string> m_variables; // needed for df.to_eigen()

    KMeans(int n_clusters, int max_iter, int random_state, std::vector<std::string> variables)
        : n_clusters(n_clusters), max_iter(max_iter), random_state(random_state), m_variables(std::move(variables)) {}

    // fit expects the (Dirichlet/DP) weight prior for the stick-breaking betas
    void fit(
    const DataFrame& df,
    cl::Buffer& means_buffer,
    cl::Buffer& cholesky_buffer,
    cl::Buffer& weights_buffer,
    cl::Buffer& lognorm_const_buffer,
    // Priors
    CType weight_concentration_prior,
    CType mean_precision_prior,
    const Eigen::VectorXd& mean_prior,
    CType degrees_of_freedom_prior,
    const Eigen::MatrixXd& covariance_prior,
    std::vector<int>* out_labels = nullptr
)
{
    auto& opencl = OpenCLConfig::get();
    Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic> X =
        df.to_eigen<false, ArrowType, contains_null>(m_variables);

    const int n_samples = static_cast<int>(X.rows());
    if (n_samples == 0) return;
    const int d = static_cast<int>(X.cols());
    const int K = n_clusters;

    // -------------------- KMeans++ initialization --------------------
    Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic> centroids(K, d);
    Eigen::VectorXi labels(n_samples);

    std::mt19937 gen(static_cast<uint32_t>(random_state));
    std::uniform_int_distribution<int> unif0(n_samples > 0 ? 0 : 0, n_samples > 0 ? n_samples - 1 : 0);
    const int first = unif0(gen);
    centroids.row(0) = X.row(first);

    Eigen::Array<CType, Eigen::Dynamic, 1> dist2(n_samples);
    for (int i = 0; i < n_samples; ++i) dist2(i) = (X.row(i) - centroids.row(0)).squaredNorm();

    std::uniform_real_distribution<double> urand(0.0, 1.0);
    for (int k = 1; k < K; ++k) {
        CType sumd = dist2.sum();
        if (!(sumd > 0)) { centroids.row(k) = X.row(unif0(gen)); continue; }

        double r = urand(gen) * static_cast<double>(sumd);
        CType cumsum = 0; int chosen = 0;
        for (int i = 0; i < n_samples; ++i) { cumsum += dist2(i); if (static_cast<double>(cumsum) >= r) { chosen = i; break; } }
        centroids.row(k) = X.row(chosen);

        for (int i = 0; i < n_samples; ++i) { CType dnew = (X.row(i) - centroids.row(k)).squaredNorm(); if (dnew < dist2(i)) dist2(i) = dnew; }
    }

    // -------------------- Lloyd's iterations --------------------
    Eigen::Matrix<CType, Eigen::Dynamic, 1> best_dist(n_samples);
    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < n_samples; ++i) {
            CType bd = std::numeric_limits<CType>::max(); int bk = 0;
            for (int k = 0; k < K; ++k) {
                CType dd = (X.row(i) - centroids.row(k)).squaredNorm(); if (dd < bd) { bd = dd; bk = k; }
            }
            labels(i) = bk; best_dist(i) = bd;
        }

        Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic> new_centroids = Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic>::Zero(K, d);
        Eigen::VectorXi counts = Eigen::VectorXi::Zero(K);

        for (int i = 0; i < n_samples; ++i) { new_centroids.row(labels(i)) += X.row(i); counts(labels(i))++; }
        for (int k = 0; k < K; ++k) {
            if (counts(k) > 0) new_centroids.row(k) /= static_cast<CType>(counts(k));
            else {
                int far_i = 0; CType far_d = -1;
                for (int i = 0; i < n_samples; ++i) { if (best_dist(i) > far_d) { far_d = best_dist(i); far_i = i; } }
                new_centroids.row(k) = X.row(far_i);
            }
        }

        CType move = (centroids - new_centroids).norm();
        centroids = new_centroids;
        if (move < static_cast<CType>(1e-7)) break;
    }

    // -------------------- Output labels --------------------
    if (out_labels) { out_labels->resize(n_samples); for (int i = 0; i < n_samples; ++i) (*out_labels)[i] = labels(i); }

    // -------------------- Posterior parameters --------------------
    std::vector<CType> all_cholesky(static_cast<size_t>(K) * d * d, CType(0));
    std::vector<CType> lognorm_consts; lognorm_consts.reserve(K);

    Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic> centroids_col_major = Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic>::Zero(d, K);

    const CType beta0 = mean_precision_prior;
    const Eigen::VectorXd& m0 = mean_prior;
    const CType nu0 = degrees_of_freedom_prior;
    const Eigen::MatrixXd& W0 = covariance_prior;
    const Eigen::MatrixXd W0_inv = W0.inverse();
    const CType jitter = static_cast<CType>(1e-12);

    std::vector<int> nk(K, 0);
    for (int i = 0; i < n_samples; ++i) nk[labels(i)]++;

    for (int k = 0; k < K; ++k) {
        // empirical mean & scatter
        Eigen::VectorXd mean_emp = Eigen::VectorXd::Zero(d);
        Eigen::MatrixXd Sk = Eigen::MatrixXd::Zero(d,d);
        for (int i = 0; i < n_samples; ++i) {
            if (labels(i) == k) { mean_emp += X.row(i).transpose(); }
        }
        if (nk[k] > 0) mean_emp /= nk[k];

        for (int i = 0; i < n_samples; ++i) {
            if (labels(i) == k) {
                Eigen::VectorXd diff = X.row(i).transpose() - mean_emp;
                Sk.noalias() += diff * diff.transpose();
            }
        }

        // Normal-Wishart posterior
        CType beta_k = beta0 + nk[k];
        CType nu_k = nu0 + nk[k];
        Eigen::VectorXd m_k = (nk[k] > 0) ? (beta0 * m0 + nk[k] * mean_emp)/beta_k : m0;

        Eigen::MatrixXd Wk_inv = W0_inv + Sk;
        if (nk[k] > 0) { Eigen::VectorXd diff = mean_emp - m0; Wk_inv += (beta0*nk[k]/beta_k) * (diff*diff.transpose()); }
        Eigen::MatrixXd Wk = Wk_inv.inverse();

        // Save posterior mean
        for (int col = 0; col < d; ++col) centroids_col_major(col,k) = m_k(col);

        // Save Cholesky of expected precision: L L^T = nu_k * Wk
        Eigen::MatrixXd cov_exp = Wk / (nu_k - d - 1); // optional if you want covariance
        Eigen::MatrixXd prec_exp = nu_k * Wk; // expected precision
        Eigen::LLT<Eigen::MatrixXd> llt(prec_exp + jitter * Eigen::MatrixXd::Identity(d,d));
        Eigen::MatrixXd L = llt.matrixL();
        for (int col=0; col<d; ++col) for (int row=0; row<d; ++row) all_cholesky[static_cast<size_t>(k)*d*d + col*d + row] = L(row,col);

        // Expected log|Lambda_k|
        CType elogLambda = 0;
        for (int i=1;i<=d;++i) elogLambda += digamma((nu_k + 1 - i)/2.0);
        elogLambda += d*std::log(2.0) + std::log(Wk.determinant());

        CType lognorm_const = 0.5 * elogLambda - 0.5 * d * std::log(2.0*util::pi<double>());
        lognorm_consts.push_back(lognorm_const);
    }

    // -------------------- Stick-breaking weights --------------------
    std::vector<CType> alpha_beta(2*K, 0);
    if (K>0) {
        std::vector<int> cumsum_rev(K,0);
        cumsum_rev[0] = nk[K-1];
        for (int i=1;i<K;++i) cumsum_rev[i] = cumsum_rev[i-1]+nk[K-1-i];

        for (int k=0;k<K;++k) {
            alpha_beta[2*k] = 1 + nk[k];
            if (k < K-1) {
                int idx = (K-2)-k;
                alpha_beta[2*k+1] = weight_concentration_prior + cumsum_rev[idx];
            } else alpha_beta[2*k+1] = weight_concentration_prior;
        }
    }
    std::vector<CType> elog_weights(K,0);
    for (int k=0;k<K;++k) {
        CType term = digamma(alpha_beta[2*k]) - digamma(alpha_beta[2*k]+alpha_beta[2*k+1]);
        for (int j=0;j<k;++j) term += digamma(alpha_beta[2*j+1]) - digamma(alpha_beta[2*j]+alpha_beta[2*j+1]);
        elog_weights[k] = term;
    }

    // -------------------- Copy to OpenCL buffers --------------------
    opencl.copy_to_buffer(centroids_col_major.data(), means_buffer, static_cast<size_t>(K)*d);
    opencl.copy_to_buffer(all_cholesky.data(), cholesky_buffer, static_cast<size_t>(K)*d*d);
    opencl.copy_to_buffer(elog_weights.data(), weights_buffer, static_cast<size_t>(K));
    opencl.copy_to_buffer(lognorm_consts.data(), lognorm_const_buffer, static_cast<size_t>(K));
}

};





void CAVI::init_param(int random_state, const DataFrame& df) {
    auto& opencl = OpenCLConfig::get();
    int d = static_cast<int>(m_variables.size());
    switch (m_training_type->id()) {
        case Type::DOUBLE: {
                m_means_buffer = opencl.new_buffer<double>(static_cast<size_t>(m_n_components) * d);
                m_Cholesky_buffer = opencl.new_buffer<double>(static_cast<size_t>(m_n_components) * d * d);
                m_weights_buffer = opencl.new_buffer<double>(static_cast<size_t>(m_n_components));
                m_lognorm_consts_buffer = opencl.new_buffer<double>(static_cast<size_t>(m_n_components));
                _init_param<arrow::DoubleType>(random_state, df);
            break;
        }
        case Type::FLOAT: {
                m_means_buffer = opencl.new_buffer<float>(static_cast<size_t>(m_n_components) * d);
                m_Cholesky_buffer = opencl.new_buffer<float>(static_cast<size_t>(m_n_components) * d * d);
                m_weights_buffer = opencl.new_buffer<float>(static_cast<size_t>(m_n_components));
                m_lognorm_consts_buffer = opencl.new_buffer<float>(static_cast<size_t>(m_n_components));
                _init_param<arrow::FloatType>(random_state, df);
            break;
        }
        default:
            throw std::invalid_argument("Unsupported training type for initialization.");
    }
}

template <typename ArrowType>
void CAVI::_init_param(int random_state,
                       const DataFrame& df) {
    using CType = typename ArrowType::c_type;

    int n_samples = df.num_rows();
    int n_components = m_n_components;
    auto& opencl = OpenCLConfig::get();

    // Allocate responsibilities buffer (zeroed). Not filled yet.
    std::vector<CType> resp_host(static_cast<size_t>(n_samples) * n_components, CType(0));
    m_responsibilities_buffer =
        opencl.new_buffer<CType>(static_cast<size_t>(n_samples) * n_components);
    opencl.copy_to_buffer(resp_host.data(), m_responsibilities_buffer,
                          static_cast<size_t>(n_samples) * n_components);

    // Run KMeans+VI initialization
    KMeans<ArrowType, false> kmeans(m_n_components, m_max_iter, random_state, m_variables);

    std::vector<int> labels;
    kmeans.fit(df,
           m_means_buffer,
           m_Cholesky_buffer,
           m_weights_buffer,
           m_lognorm_consts_buffer,
           static_cast<CType>(m_weight_concentration_prior.value_or(1.0)),
           static_cast<CType>(m_mean_precision_prior.value_or(1.0)),
           m_mean_prior,
           static_cast<CType>(m_degrees_of_freedom_prior.value_or(d + 2.0)),
           m_covariance_prior,
           &labels);
}


void CAVI::infer(const DataFrame& df, const std::vector<std::string>& variables) {
    // 1. Set m_training_type
    m_training_type = df.same_type(variables);
    m_variables = variables;
    // 2. Set m_training_data
    m_training_data = _copy_training_data(df, variables);
    // 4. Dispatch to _infer with correct ArrowType
    switch (m_training_type->id()) {
        case Type::DOUBLE:
            _infer<arrow::DoubleType>(df);
            break;
        case Type::FLOAT:
            _infer<arrow::FloatType>(df);
            break;
        default:
            throw std::invalid_argument("Unsupported training type for inference.");
    }
}


// In CAVI.cpp (definition)
template <typename ArrowType>
void CAVI::_infer(const DataFrame& df) {
    using CType = typename ArrowType::c_type; // float or double
    const int n_components = m_n_components;
    const int max_iter = m_max_iter;
    const double tol = m_tol;
    const double reg_covar = m_reg_covar;
    const int n_init = std::max(1, m_n_init);

    // convenience sizes
    const int N = static_cast<int>(df.num_rows()); // or however you get N
    const int D = static_cast<int>(m_variables.size());

    auto& opencl = OpenCLConfig::get();

    // --- Multi-start loop (pick best ELBO across initializations) ---
    double best_elbo = -std::numeric_limits<double>::infinity();

    // Host-side storage for best parameters (double precision)
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> best_means_host;
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> best_covariances_host;
    Eigen::VectorXd best_weights_host;

    // Host buffers reused across initializations
    std::vector<double> host_resp(static_cast<size_t>(N) * n_components);

    for (int init_idx = 0; init_idx < n_init; ++init_idx) {
        // Initialize parameters for this init; this should set device buffers:
        // m_means_buffer, m_Cholesky_buffer (precision chol), m_responsibilities_buffer (maybe initialized), etc.
        init_param(m_random_state + init_idx, df);

        double prev_elbo = -std::numeric_limits<double>::infinity();
        double cur_elbo  = -std::numeric_limits<double>::infinity();
        bool converged = false;

        for (int iter = 0; iter < max_iter; ++iter) {
            // ===== E-step =====
            // Use your provided helper; adapt the GMLType template as needed (MultivariateGML or Univariate)
            // Here we assume MultivariateGML; change template parameter if needed.
            // The _e_step implementation writes responsibilities (N x K) into m_responsibilities_buffer.
            _e_step<ArrowType, MultivariateGML>(m_training_data, N, m_responsibilities_buffer);

            // Read responsibilities back to host (we also later compute Nk from it)
            opencl.read_from_buffer(host_resp.data(), m_responsibilities_buffer, static_cast<size_t>(N) * n_components);

            // Compute Nk on host (column sums)
            std::vector<double> Nk(n_components, 0.0);
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < n_components; ++k) {
                    Nk[k] += host_resp[static_cast<size_t>(n) * n_components + k];
                }
            }

            // ===== M-step =====
            // m_step will itself read responsibilities from device and push updated parameters back to device buffers
            // We pass data as Eigen matrix; construct X from df or assume you have a host matrix X available.
            // Here I convert df -> Eigen::MatrixXd X (dense), adapt if you already have X.
             Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic> X =
            df.to_eigen<false, ArrowType, false>(m_variables);
            m_step<ArrowType>(X); // updates device buffers and internal m_alpha/m_beta, etc.

            // ===== ELBO computation & convergence check =====
            // compute_lower_bound expects Nk as std::vector<double>, N and D
            cur_elbo = compute_lower_bound<ArrowType>(Nk, N, D);

            double elbo_diff = (iter == 0) ? std::abs(cur_elbo - prev_elbo) : std::abs(cur_elbo - prev_elbo);
            if (iter > 0 && elbo_diff < tol) {
                converged = true;
            }
            prev_elbo = cur_elbo;

            if (converged) break;
        } // end iter loop

        // Final ELBO for this initialization
        double final_elbo = cur_elbo;

        if (final_elbo > best_elbo) {
        best_elbo = final_elbo;

        // --- 1) Means ---
        std::vector<CType> host_means_ct(static_cast<size_t>(n_components) * D);
        opencl.read_from_buffer(host_means_ct.data(), m_means_buffer, static_cast<size_t>(n_components) * D);

        m_means.clear();
        m_means.reserve(n_components);
        for (int k = 0; k < n_components; ++k) {
            Eigen::VectorXd mean_k(D);
            for (int d = 0; d < D; ++d) {
                mean_k[d] = static_cast<double>(host_means_ct[static_cast<size_t>(k) * D + d]);
            }
            m_means.push_back(std::move(mean_k));
        }

        // --- 2) Cholesky of precision → covariance ---
        std::vector<double> host_prec_chol_vec(static_cast<size_t>(n_components) * D * D);
        opencl.read_from_buffer(host_prec_chol_vec.data(), m_Cholesky_buffer,
                                static_cast<size_t>(n_components) * D * D);

        m_covariances.clear();
        m_covariances.reserve(n_components);

        for (int k = 0; k < n_components; ++k) {
            Eigen::MatrixXd U = Eigen::MatrixXd::Zero(D, D);
            const size_t base = static_cast<size_t>(k) * D * D;
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    double v = host_prec_chol_vec[base + static_cast<size_t>(r) * D + c];
                    U(r, c) = v; // upper-triangular from device
                }
            }
            Eigen::MatrixXd precision = U.transpose() * U;
            precision += reg_covar * Eigen::MatrixXd::Identity(D, D); // regularize
            Eigen::MatrixXd cov = precision.inverse();
            m_covariances.push_back(std::move(cov));
        }

        // --- 3) Weights from responsibilities ---
        Eigen::VectorXd weights(n_components);
        double cumprod = 1.0;
        for (int k = 0; k < n_components; ++k) {
        double mv = m_alpha[k] / (m_alpha[k] + m_beta[k]);
        weights(k) = mv * cumprod;
        cumprod *= (1.0 - mv);
        }
        m_mixture_weights = weights;

        }

    } // end init loop

    // Done
}


template <typename ArrowType, typename GMLType>
void CAVI::_e_step(cl::Buffer& data_buffer,
                   int m,
                   cl::Buffer& responsabilities) const {
    using CType = typename ArrowType::c_type;
    auto d = static_cast<int>(m_variables.size());   // data dimension
    auto& opencl = OpenCLConfig::get();

    // Holds logsumexp for each row
    auto res = opencl.new_buffer<CType>(m);

    // ---- Compute digamma_sum ----
    double digamma_sum = 0.0;
    for (int i = 1; i <= d; ++i) {
        digamma_sum += digamma(0.5 * (m_degrees_of_freedom_prior + 1.0 - i));
    }

    // ---- Estimate chunk size ----
    auto& device = opencl.device();
    auto max_global_mem = device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
    size_t elem_size = sizeof(CType);

    size_t tmp_mat_per_elem = m_n_components * d;
    size_t mat_logls_per_elem = m_n_components;
    size_t max_bytes = max_global_mem / 4; // safety margin
    size_t bytes_per_point = elem_size * (tmp_mat_per_elem + mat_logls_per_elem);

    int estimated_chunk_size = static_cast<int>(max_bytes / bytes_per_point);
    constexpr int max_safe_chunk = 32768;
    constexpr int min_safe_chunk = 4096;

    int chunk_size = std::clamp(estimated_chunk_size, min_safe_chunk, std::min(max_safe_chunk, m));
    int allocated_m = std::min(m, chunk_size);
    int iterations = static_cast<int>(std::ceil(static_cast<double>(m) / allocated_m));

    auto mat_logls = opencl.new_buffer<CType>(m_n_components * allocated_m);

    cl::Buffer tmp_mat_buffer;
    if constexpr (std::is_same_v<GMLType, MultivariateGML>) {
        tmp_mat_buffer = opencl.new_buffer<CType>(m_n_components * allocated_m * d);
    }

    auto process_chunk = [&](int offset, int rows_in_chunk) {
        // Compute log-likelihoods for this chunk
        GMLType::template execute_logl_gm<ArrowType>(
            m_means_buffer,          // training_vec
            m_n_components,          // training_rows (components)
            data_buffer,             // test_mat
            m,                       // test_physical_rows (all data)
            offset,                  // test_offset
            rows_in_chunk,           // test_length (rows in chunk)
            d,                       // matrices_cols (features)
            m_Cholesky_buffer,
            m_lognorm_consts_buffer,
            tmp_mat_buffer,          // unused in univariate
            mat_logls,               // output matrix [K × rows_in_chunk]
            m_degrees_of_freedom_prior,
            m_mean_precision_prior,
            digamma_sum,
            m_weights_buffer
        );

        // Compute logsumexp across components for each row
        opencl.logsumexp_cols_offset<ArrowType>(
            mat_logls,
            m_n_components,
            rows_in_chunk,
            res,
            offset
        );

        // Subtract logsumexp, exponentiate, normalize into responsibilities
        opencl.subtract_exp_normalize<ArrowType>(
            mat_logls,              // [rows_in_chunk × K], col-major
            rows_in_chunk,
            m_n_components,
            res,                    // global [m] logsumexp
            offset,
            responsabilities,       // [m × K], col-major
            m                       // total rows
        );
    };

    // ---- Iterate over chunks ----
    if (iterations == 1) {
        process_chunk(0, m);
    } else {
        for (int i = 0; i < iterations - 1; ++i) {
            process_chunk(i * allocated_m, allocated_m);
        }
        auto remaining_m = m - (iterations - 1) * allocated_m;
        process_chunk(m - remaining_m, remaining_m);
    }
}



template <typename ArrowType>
void CAVI::m_step(
    const Eigen::Matrix<typename ArrowType::c_type, Eigen::Dynamic, Eigen::Dynamic>& X
) {
    using CType = typename ArrowType::c_type;
    const int N = static_cast<int>(X.rows());
    const int D = static_cast<int>(X.cols());
    const int K = m_n_components;

    auto& opencl = OpenCLConfig::get();

    // --- Read responsibilities from GPU ---
    std::vector<CType> resp(static_cast<size_t>(N) * K);
    opencl.read_from_buffer(resp.data(), m_responsibilities_buffer, N * K );

    // --- Priors ---
    const double gamma  = m_weight_concentration_prior.value_or(1.0);
    const double kappa0 = m_mean_precision_prior.value_or(1.0);
    const double nu0    = m_degrees_of_freedom_prior.value_or(D + 2.0);

    Eigen::VectorXd m0(D);
    if (m_mean_prior && m_mean_prior->size() == D) {
        m0 = *m_mean_prior;
    } else {
        m0.setZero();
        for (int n = 0; n < N; ++n)
            m0 += X.row(n).template cast<double>();
        m0 /= static_cast<double>(N);
    }

    Eigen::MatrixXd W0(D, D);
    if (m_covariance_prior && m_covariance_prior->rows() == D) {
        W0 = *m_covariance_prior;
    } else {
        W0.setIdentity();
    }
    Eigen::MatrixXd W0_inv = W0.inverse();

    // --- Sufficient statistics ---
    Eigen::VectorXd Nk = Eigen::VectorXd::Zero(K);
    Eigen::MatrixXd x_sum = Eigen::MatrixXd::Zero(K, D);
    std::vector<Eigen::MatrixXd> S_k(K, Eigen::MatrixXd::Zero(D, D));

    for (int n = 0; n < N; ++n) {
        Eigen::VectorXd xn = X.row(n).template cast<double>();
        for (int k = 0; k < K; ++k) {
            double r = resp[n * K + k];
            if (r > 0.0) {
                Nk[k] += r;
                x_sum.row(k) += r * xn.transpose();
                S_k[k] += r * (xn * xn.transpose());
            }
        }
    }

    // --- Outputs to GPU ---
    std::vector<CType> host_means(static_cast<size_t>(K) * D);
    std::vector<CType> host_prec_chol(static_cast<size_t>(K) * D * D);
    std::vector<CType> host_lognorm(K);
    std::vector<CType> elogpi(K);

    m_alpha.resize(K);
    m_beta.resize(K);

    // --- Per-component updates ---
    for (int k = 0; k < K; ++k) {
        double nk = Nk[k];
        double nk_eff = (nk > 1e-12) ? nk : 0.0;

        Eigen::VectorXd xbar = (nk_eff > 0.0)
            ? (x_sum.row(k).transpose() / nk_eff)
            : m0;

        Eigen::MatrixXd scatter = S_k[k] - nk_eff * (xbar * xbar.transpose());
        scatter.diagonal().array() += 1e-12;

        double kappa_k = kappa0 + nk_eff;
        double nu_k    = nu0    + nk_eff;

        Eigen::VectorXd m_k = (kappa0 * m0 + nk_eff * xbar) / kappa_k;

        Eigen::VectorXd diff = xbar - m0;
        Eigen::MatrixXd Wk_inv = W0_inv
                               + scatter
                               + (kappa0 * nk_eff / kappa_k) * (diff * diff.transpose());
        Eigen::MatrixXd Wk = Wk_inv.llt().solve(Eigen::MatrixXd::Identity(D, D));

        // Expected precision = nu_k * W_k
        Eigen::MatrixXd expected_precision = nu_k * Wk;

        // Store mean
        for (int d = 0; d < D; ++d)
            host_means[k * D + d] = static_cast<CType>(m_k[d]);

        // Store precision chol + compute lognorm const
        Eigen::LLT<Eigen::MatrixXd> llt(expected_precision);
        Eigen::MatrixXd U = llt.matrixU();

        const double eps = 1e-12;
        double sum_log_diag = 0.0;

        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < D; ++c) {
                double val = (c >= r) ? U(r, c) : 0.0;
                host_prec_chol[k * D * D + r * D + c] = static_cast<CType>(val);
            }
            double diag = std::max(U(r, r), eps);
            sum_log_diag += std::log(diag);
        }

        double lognorm_const =
            + sum_log_diag - 0.5 * static_cast<double>(D) * std::log(2.0 * util::pi<double>());
        host_lognorm[k] = static_cast<CType>(lognorm_const);
    }

    // --- Compute stick-breaking expected log mixture weights ---
    double suffix_sum = 0.0;

    for (int k = K - 1; k >= 0; --k) {
        m_alpha[k] = 1.0 + nk[k];
        m_beta[k]  = m_weight_concentration_prior + suffix_sum;
        suffix_sum += nk[k];
    }

    std::vector<double> elogv(K), elog1mv(K);
    for (int k = 0; k < K; ++k) {
        double a = m_alpha[k], b = m_beta[k];
        double ab = a + b;
        elogv[k]   = digamma(a) - digamma(ab);
        elog1mv[k] = digamma(b) - digamma(ab);
    }

    double prefix_sum = 0.0;
    for (int k = 0; k < K; ++k) {
        double e = elogv[k] + prefix_sum;
        elogpi[k] = static_cast<CType>(e);
        prefix_sum += elog1mv[k];
    }

    // --- Copy results to GPU ---
    opencl.copy_to_buffer(host_means.data(), m_means_buffer, static_cast<size_t>(K) * D );
    opencl.copy_to_buffer(host_prec_chol.data(), m_Cholesky_buffer, static_cast<size_t>(K) * D * D );
    opencl.copy_to_buffer(elogpi.data(), m_weights_buffer, static_cast<size_t>(K) );
    opencl.copy_to_buffer(host_lognorm.data(), m_lognorm_consts_buffer, static_cast<size_t>(K) );
}





template <typename ArrowType>
double compute_entropy_term_gpu(
    const cl::Buffer& responsibilities, // N x K
    unsigned int N,
    unsigned int K
) {
    auto& opencl = OpenCLConfig::get();
    const int total_size = static_cast<int>(N * K);

    // Allocate temp buffer
    cl::Buffer mul_log_buffer = opencl.new_buffer<typename ArrowType::c_type>(total_size);

    auto& k_mul_log_elementwise = opencl.kernel(
    OpenCL_kernel_traits<ArrowType>::mul_log_elementwise);

    // Order MUST match the kernel definition
    k_mul_log_elementwise.setArg(0, responsibilities); // input
    k_mul_log_elementwise.setArg(1, mul_log_buffer);   // output
    k_mul_log_elementwise.setArg(2, static_cast<int>(total_size)); // size

    // Launch kernel: one work-item per element
    auto& queue = opencl.queue();
    RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
        k_mul_log_elementwise, cl::NullRange,
        cl::NDRange(total_size), cl::NullRange
    ));

    // Sum results
    cl::Buffer sum_buffer = opencl.sum1d<ArrowType>(mul_log_buffer, total_size);

    // Read back and negate
    typename ArrowType::c_type sum_val = 0;
    opencl.read_from_buffer(&sum_val, sum_buffer, 1);

    return -static_cast<double>(sum_val);
}


// helper used below (put it somewhere common)
inline double log_multivariate_gamma(int d, double a) {
    static const double LOG_PI = std::log(util::pi<double>);
    double out = 0.25 * d * (d - 1) * LOG_PI;
    for (int i = 1; i <= d; ++i) out += std::lgamma(a + 0.5 * (1 - i));
    return out;
}

template <typename ArrowType>
double CAVI::compute_lower_bound(const std::vector<double>& Nk,
                                int N,
                                int D)
{
    using CType = typename ArrowType::c_type; // float or double
    const int K = m_n_components;

    auto& opencl = OpenCLConfig::get();

    // 1) GPU entropy term: -sum_{n,k} r_{nk} log r_{nk}
    const double neg_sum_rlogr = compute_entropy_term_gpu<ArrowType>(
        m_responsibilities_buffer, static_cast<unsigned int>(N), static_cast<unsigned int>(K));

    // 2) Posterior hyperparameters from Nk
    const double kappa0 = m_mean_precision_prior.value_or(1.0);
    const double nu0    = m_degrees_of_freedom_prior.value_or(D + 2.0);

    std::vector<double> kappa(K), nu(K);
    for (int k = 0; k < K; ++k) {
        kappa[k] = kappa0 + Nk[k];
        nu[k]    = nu0    + Nk[k];
    }

    // 3) Read Cholesky U_k = chol(nu_k * W_k) from device (full D×D slot per component)
    std::vector<CType> cholU_ct(static_cast<size_t>(K) * D * D);
    opencl.read_from_buffer(cholU_ct.data(), m_Cholesky_buffer, static_cast<size_t>(K) * D * D);

    // 4) Normalized log-det of precision Cholesky:
    //    ldpc[k] = sum_i log(U_ii) - 0.5 * D * log(nu_k)
    std::vector<double> ldpc(K, 0.0);
    for (int k = 0; k < K; ++k) {
        const size_t base = static_cast<size_t>(k) * D * D;
        double sumlogU = 0.0;
        for (int i = 0; i < D; ++i) {
            const double uii = static_cast<double>(cholU_ct[base + static_cast<size_t>(i) * D + i]);
            sumlogU += std::log(std::max(uii, 1e-12));
        }
        ldpc[k] = sumlogU - 0.5 * D * std::log(std::max(nu[k], 1e-12));
    }

    // 5) Wishart log-normalizer (sklearn's simplified form for full covariance):
    //    sum_k [ -0.5*nu_k*D*log(2) - logGamma_D(nu_k/2) + 0.5*(nu_k - D - 1)*ldpc[k] ]
    double log_wishart = 0.0;
    for (int k = 0; k < K; ++k) {
        log_wishart +=
            -0.5 * nu[k] * D * std::log(2.0)
            - log_multivariate_gamma(D, 0.5 * nu[k])
            + 0.5 * (nu[k] - D - 1.0) * ldpc[k];
    }

    // 6) DP prior normalization: -sum_k betaln(1, gamma)
    const double gamma = m_weight_concentration_prior.value_or(1.0);
    const double log_norm_weight =
        - static_cast<double>(K) * (std::lgamma(1.0) + std::lgamma(gamma) - std::lgamma(1.0 + gamma));

    // 7) Mean-precision penalty: -0.5 * D * sum_k log(kappa_k)
    double mean_precision_penalty = 0.0;
    for (int k = 0; k < K; ++k)
        mean_precision_penalty += std::log(std::max(kappa[k], 1e-12));
    mean_precision_penalty *= -0.5 * D;

    // 8) Assemble sklearn-style lower bound
    const double lower_bound =
          neg_sum_rlogr
        - log_wishart
        - log_norm_weight
        + mean_precision_penalty;

    return lower_bound;
}



}  // namespace dpm

#endif  // PYBNESIAN_DPM_CAVI_HPP
