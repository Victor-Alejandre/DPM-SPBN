// Define this BEFORE including cmath to expose M_SQRT1_2
#define _USE_MATH_DEFINES 

#include <factors/continuous/CDPM.hpp>
#include <cmath>
#include <omp.h>
#include <random>

// Include CAVI header so we can instantiate it in the constructor
#include <dpm/CAVI_CPU.hpp> 

namespace {

    double beta_log(double a, double b) {
        return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    }

    double incbeta(double a, double b, double x) {
        if (x < 0.0 || x > 1.0) return util::nan<double>;
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;

        if (x > (a + 1.0) / (a + b + 2.0)) {
            return 1.0 - incbeta(b, a, 1.0 - x);
        }

        const int MAX_ITER = 200;
        const double EPS = 1.0e-10;
        const double TINY = 1.0e-30;

        double lbeta = beta_log(a, b);
        double front = std::exp(a * std::log(x) + b * std::log(1.0 - x) - lbeta) / a;

        double f = 1.0, c = 1.0, d = 0.0;
        
        for (int i = 1; i <= MAX_ITER; ++i) {
            int m = i / 2;
            double numerator;
            if (i % 2 == 0) {
                numerator = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
            } else {
                numerator = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
            }
            
            d = 1.0 + numerator * d;
            if (std::abs(d) < TINY) d = TINY;
            d = 1.0 / d;
            
            c = 1.0 + numerator / c;
            if (std::abs(c) < TINY) c = TINY;
            
            double delta = c * d;
            f *= delta;
            
            if (std::abs(delta - 1.0) < EPS) {
                return front * (f - 1.0);
            }
        }
        return front * (f - 1.0);
    }

    double student_t_cdf(double t, double nu) {
        if (std::isnan(t)) return util::nan<double>;
        
        if (nu > 1000.0) {
            return 0.5 * std::erfc(-t * M_SQRT1_2);
        }

        double x = nu / (t * t + nu);
        double p = 0.5 * incbeta(0.5 * nu, 0.5, x);

        if (t > 0) {
            return 1.0 - p;
        } else {
            return p;
        }
    }
}

namespace factors::continuous {

std::shared_ptr<Factor> CDPMType::new_factor(const BayesianNetworkBase&,
                                             const std::string& variable,
                                             const std::vector<std::string>& evidence,
                                             py::args args,
                                             py::kwargs kwargs) const {
    if (kwargs && kwargs.contains("inference_method")) {
        auto proto = kwargs["inference_method"].cast<std::shared_ptr<dpm::InferenceMethod>>();
        auto safe_clone = dpm::InferenceMethod::keep_python_alive(proto->clone());
        return std::make_shared<CDPM>(variable, evidence, safe_clone);
    }
    return std::make_shared<CDPM>(variable, evidence);
}

std::shared_ptr<Factor> CDPMType::new_factor(const ConditionalBayesianNetworkBase&,
                                             const std::string& variable,
                                             const std::vector<std::string>& evidence,
                                             py::args args,
                                             py::kwargs kwargs) const {
    if (kwargs && kwargs.contains("inference_method")) {
        auto proto = kwargs["inference_method"].cast<std::shared_ptr<dpm::InferenceMethod>>();
        auto safe_clone = dpm::InferenceMethod::keep_python_alive(proto->clone());
        return std::make_shared<CDPM>(variable, evidence, safe_clone);
    }
    return std::make_shared<CDPM>(variable, evidence);
}

CDPM::CDPM(std::string variable, std::vector<std::string> evidence)
    : CDPM(variable, evidence, std::make_shared<dpm::CAVI>()) {}

CDPM::CDPM(std::string variable, std::vector<std::string> evidence, std::shared_ptr<dpm::InferenceMethod> inference_method)
    : Factor(variable, evidence),
      m_variables(),
      m_fitted(false),
      m_inference_method(inference_method),
      m_training_type(arrow::float64()),
      m_joint(),
      m_marg() {
    
    m_variables.reserve(evidence.size() + 1);
    m_variables.push_back(variable);
    for (const auto& e : evidence) {
        m_variables.push_back(e);
    }

    m_joint = DPM(m_variables, inference_method);
    
    if (!this->evidence().empty()) {
        m_marg = DPM(this->evidence(), inference_method);
    }
}

void CDPM::fit(const DataFrame& df) {
    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: _fit<arrow::DoubleType>(df); break;
        case arrow::Type::FLOAT: _fit<arrow::FloatType>(df); break;
        default:
             auto type = df.same_type(m_variables);
             m_training_type = type;
             if (type->id() == arrow::Type::DOUBLE) _fit<arrow::DoubleType>(df);
             else if (type->id() == arrow::Type::FLOAT) _fit<arrow::FloatType>(df);
             else throw std::invalid_argument("Unsupported training type for CDPM.");
             break;
    }
}

template <typename ArrowType>
void CDPM::_fit(const DataFrame& df) {
    using CType = typename ArrowType::c_type;

    m_joint.fit(df);
    N = m_joint.num_instances();
    m_training_type = m_joint.data_type();
    m_fitted = true;

    if (!this->evidence().empty()) {
        auto& opencl = OpenCLConfig::get();
        const auto& means = m_joint.means();
        const auto& covs = m_joint.covariances();
        const auto& mixture_weights = m_joint.mixture_weights();
        const auto& dofs = m_joint.degrees_of_freedom();
        int d_evidence = static_cast<int>(this->evidence().size());
        size_t K = means.size();
        
        std::vector<Eigen::MatrixXd> marg_means; 
        std::vector<Eigen::MatrixXd> marg_covs;
        marg_means.reserve(K);
        marg_covs.reserve(K);

        m_cond_transform.resize(K);
        m_cond_intercept.resize(K);
        m_cond_cov.resize(K);
        m_marg_prec.resize(K);
        m_marg_logdet.resize(K);

        #pragma omp parallel for
        for (int k = 0; k < static_cast<int>(K); ++k) {
            Eigen::MatrixXd S_xx = covs[k].bottomRightCorner(d_evidence, d_evidence);

            Eigen::LLT<Eigen::MatrixXd> llt(S_xx);
            
            // 1. Check for Cholesky failure (non-positive-definite)
            if (llt.info() != Eigen::Success) {
                // 2. Add a small jitter (1e-6) to the diagonal to restore positive-definiteness
                double jitter = 1e-6;
                S_xx.diagonal().array() += jitter;
                
                // 3. Recompute
                llt.compute(S_xx);
                
                // 4. Hard abort if it still fails (prevents silent NaN corruption)
                if (llt.info() != Eigen::Success) {
                    throw std::runtime_error("CDPM fit failed: Covariance matrix for component " + 
                                             std::to_string(k) + " is severely ill-conditioned.");
                }
            }
            
            m_marg_prec[k] = llt.solve(Eigen::MatrixXd::Identity(d_evidence, d_evidence));
            m_marg_logdet[k] = 2.0 * llt.matrixLLT().diagonal().array().log().sum();

            double S_yy = covs[k](0, 0);
            Eigen::MatrixXd S_yx = covs[k].topRightCorner(1, d_evidence);
            Eigen::MatrixXd S_xy = covs[k].bottomLeftCorner(d_evidence, 1);
            Eigen::VectorXd mu_y = means[k].head(1);
            Eigen::VectorXd mu_x = means[k].tail(d_evidence);

            Eigen::MatrixXd A = S_yx * m_marg_prec[k];
            m_cond_transform[k] = A;
            m_cond_intercept[k] = mu_y - A * mu_x;

            Eigen::MatrixXd S_cond = Eigen::MatrixXd::Zero(1,1);
            S_cond(0,0) = S_yy - (A * S_xy)(0,0);
            m_cond_cov[k] = S_cond;
        }

        for(size_t k=0; k<K; ++k) {
            marg_means.push_back(means[k].tail(d_evidence)); 
            marg_covs.push_back(covs[k].bottomRightCorner(d_evidence, d_evidence));
        }

        auto train_matrix_marg = df.to_eigen<false, ArrowType>(this->evidence());
        auto marg_buffer = opencl.copy_to_buffer<CType>(train_matrix_marg->data(), static_cast<int>(N * d_evidence));
        
        m_marg.fit<ArrowType, Eigen::MatrixXd>(
            marg_means, marg_covs, mixture_weights, dofs, marg_buffer, m_joint.data_type(), static_cast<int>(N)
        );
    }
}

VectorXd CDPM::logl(const DataFrame& df) const {
    check_fitted();
    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: return _logl<arrow::DoubleType>(df);
        case arrow::Type::FLOAT: return _logl<arrow::FloatType>(df);
        default: throw std::invalid_argument("Unsupported type.");
    }
}

template <typename ArrowType>
VectorXd CDPM::_logl(const DataFrame& df) const {
    using CType = typename ArrowType::c_type;

    auto combined_bitmap = df.combined_bitmap(m_variables);
    cl::Buffer buf_joint;
    if (combined_bitmap)
        buf_joint = m_joint.logl_buffer<ArrowType>(df, combined_bitmap);
    else
        buf_joint = m_joint.logl_buffer<ArrowType>(df);
    
    auto m = combined_bitmap ? util::bit_util::non_null_count(combined_bitmap, df->num_rows()) : df->num_rows();
    int m_int = static_cast<int>(m);

    if (!this->evidence().empty()) {
        cl::Buffer buf_marg;
        if (combined_bitmap)
            buf_marg = m_marg.logl_buffer<ArrowType>(df, combined_bitmap);
        else
            buf_marg = m_marg.logl_buffer<ArrowType>(df);
        auto& opencl = OpenCLConfig::get();
        auto& k_substract = opencl.kernel(OpenCL_kernel_traits<ArrowType>::substract_vectors);
        k_substract.setArg(0, buf_joint);
        k_substract.setArg(1, buf_marg);
        RAISE_ENQUEUEKERNEL_ERROR(
            opencl.queue().enqueueNDRangeKernel(k_substract, cl::NullRange, cl::NDRange(m_int), cl::NullRange));
    }

    auto& opencl = OpenCLConfig::get();
    if (combined_bitmap) {
        std::vector<CType> read_data(m_int);
        opencl.read_from_buffer(read_data.data(), buf_joint, m_int);

        VectorXd res(df->num_rows());
        auto bitmap_data = combined_bitmap->data();
        for (int i = 0, k = 0; i < df->num_rows(); ++i) {
            if (util::bit_util::GetBit(bitmap_data, i)) res(i) = static_cast<double>(read_data[k++]);
            else res(i) = util::nan<double>;
        }
        return res;
    } else {
        int n_rows = static_cast<int>(df->num_rows());
        std::vector<CType> read_data(n_rows);
        opencl.read_from_buffer(read_data.data(), buf_joint, n_rows);
        
        if constexpr (!std::is_same_v<CType, double>) {
            return Eigen::Map<const Eigen::Matrix<CType, Eigen::Dynamic, 1>>(
                read_data.data(), n_rows).template cast<double>();
        } else {
            return Eigen::Map<const Eigen::VectorXd>(
                reinterpret_cast<const double*>(read_data.data()), n_rows);
        }
    }
}

double CDPM::slogl(const DataFrame& df) const {
    check_fitted();
    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: return _slogl<arrow::DoubleType>(df);
        case arrow::Type::FLOAT: return _slogl<arrow::FloatType>(df);
        default: throw std::invalid_argument("Unsupported type.");
    }
}

template <typename ArrowType>
double CDPM::_slogl(const DataFrame& df) const {
    auto& opencl = OpenCLConfig::get();
    auto combined_bitmap = df.combined_bitmap(m_variables);
    auto m = combined_bitmap ? util::bit_util::non_null_count(combined_bitmap, df->num_rows()) : df->num_rows();
    int m_int = static_cast<int>(m);

    cl::Buffer buf_joint;
    if (combined_bitmap)
        buf_joint = m_joint.logl_buffer<ArrowType>(df, combined_bitmap);
    else
        buf_joint = m_joint.logl_buffer<ArrowType>(df);

    if (!this->evidence().empty()) {
        cl::Buffer buf_marg;
        if (combined_bitmap)
            buf_marg = m_marg.logl_buffer<ArrowType>(df, combined_bitmap);
        else
            buf_marg = m_marg.logl_buffer<ArrowType>(df);
        auto& k_substract = opencl.kernel(OpenCL_kernel_traits<ArrowType>::substract_vectors);
        k_substract.setArg(0, buf_joint);
        k_substract.setArg(1, buf_marg);
        opencl.queue().enqueueNDRangeKernel(k_substract, cl::NullRange, cl::NDRange(m_int), cl::NullRange);
    }

    auto buffer_sum = opencl.sum1d<ArrowType>(buf_joint, m_int);
    typename ArrowType::c_type result = 0;
    opencl.read_from_buffer(&result, buffer_sum, 1);
    return static_cast<double>(result);
}

py::dict CDPM::conditional_parameters(const DataFrame& evidence_values) const {
    check_fitted();
    auto evidence_type = evidence_values.same_type(this->evidence());
    if (evidence_type->id() != m_training_type->id()) throw std::invalid_argument("Data type mismatch.");
    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: return _conditional_parameters<arrow::DoubleType>(evidence_values);
        case arrow::Type::FLOAT: return _conditional_parameters<arrow::FloatType>(evidence_values);
        default: throw std::invalid_argument("Unsupported type.");
    }
}

template <typename ArrowType>
py::dict CDPM::_conditional_parameters(const DataFrame& evidence_values) const {
    if (this->evidence().empty()) throw std::invalid_argument("No evidence variables.");

    using CType = typename ArrowType::c_type;
    using MatrixTypeOut = Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using MatrixTypeCalc = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    auto X_ptr = evidence_values.to_eigen<false, ArrowType>(this->evidence());
    MatrixTypeCalc X = X_ptr->template cast<double>();
    
    int N_eval = static_cast<int>(X.rows());
    int K = m_joint.num_components();

    MatrixTypeOut out_weights(N_eval, K);
    MatrixTypeOut out_means(N_eval, K);
    MatrixTypeOut out_scales(N_eval, K);

    const auto& marg_means = m_marg.means();
    const auto& prior_weights = m_joint.mixture_weights();
    const auto& dofs = m_joint.degrees_of_freedom();
    int d_x = static_cast<int>(this->evidence().size());

    #pragma omp parallel for
    for(int i=0; i<N_eval; ++i) {
        Eigen::VectorXd x = X.row(i);
        Eigen::VectorXd log_w(K);

        for(int k=0; k<K; ++k) {
            Eigen::VectorXd diff = x - marg_means[k];
            double mahalanobis = diff.dot(m_marg_prec[k] * diff);
            double nu = dofs[k];

            // [FIXED] Included the pi normalization term required for exact relative weighting
            double log_gamma = std::lgamma((nu + d_x) * 0.5) - std::lgamma(nu * 0.5);
            double log_kern = -0.5 * (nu + d_x) * std::log(1.0 + mahalanobis / nu);
            double log_det = -0.5 * m_marg_logdet[k];
            double log_pi_term = -0.5 * d_x * std::log(nu * util::pi<double>);
            
            log_w(k) = std::log(prior_weights(k)) + log_gamma + log_det + log_kern + log_pi_term;

            double mean_val = m_cond_intercept[k](0) + m_cond_transform[k].row(0).dot(x);
            out_means(i, k) = static_cast<CType>(mean_val);

            double scale_factor = (nu + mahalanobis) / (nu + d_x);
            out_scales(i, k) = static_cast<CType>(std::sqrt(m_cond_cov[k](0, 0) * scale_factor));
        }

        double max_log = log_w.maxCoeff();
        double sum_exp = (log_w.array() - max_log).exp().sum();
        for(int k=0; k<K; ++k) {
            double w_val = std::exp(log_w(k) - max_log - std::log(sum_exp));
            out_weights(i, k) = static_cast<CType>(w_val);
        }
    }

    // [FIXED] Return the shifted conditional degrees of freedom, not the joint ones
    std::vector<double> cond_dofs(K);
    for(int k = 0; k < K; ++k) {
        cond_dofs[k] = dofs[k] + d_x;
    }

    py::dict result;
    result["weights"] = out_weights;
    result["means"] = out_means;
    result["scales"] = out_scales;
    result["dofs"] = cond_dofs; 
    return result;
}

Array_ptr CDPM::sample(int n, const DataFrame& evidence_values, unsigned int seed) const {
    check_fitted();
    if (!this->evidence().empty()) {
        auto evidence_type = evidence_values.same_type(this->evidence());
        if (evidence_type->id() != m_training_type->id()) throw std::invalid_argument("Data type mismatch.");
    }
    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: return _sample<arrow::DoubleType>(n, evidence_values, seed);
        case arrow::Type::FLOAT: return _sample<arrow::FloatType>(n, evidence_values, seed);
        default: throw std::invalid_argument("Unsupported type.");
    }
}

template <typename ArrowType>
Array_ptr CDPM::_sample(int n, const DataFrame& evidence_values, unsigned int seed) const {
    using CType = typename ArrowType::c_type;

    if (this->evidence().empty()) {
        int K = m_joint.num_components();
        const auto& weights = m_joint.mixture_weights();
        const auto& means = m_joint.means();
        const auto& covs = m_joint.covariances();
        const auto& dofs = m_joint.degrees_of_freedom();

        std::vector<CType> samples(n);
        std::mt19937 rng{seed};
        std::discrete_distribution<int> comp_dist(weights.data(), weights.data() + K);

        for(int i = 0; i < n; ++i) {
            int k = comp_dist(rng);
            double nu = dofs[k];
            double mu = means[k](0);
            double sigma = std::sqrt(covs[k](0,0));

            std::chi_squared_distribution<double> chi(nu);
            std::normal_distribution<double> norm(0.0, 1.0);
            double z = norm(rng);
            double v = chi(rng);
            double t_val = z * std::sqrt(nu / v);
            samples[i] = static_cast<CType>(mu + sigma * t_val);
        }

        arrow::NumericBuilder<ArrowType> builder;
        RAISE_STATUS_ERROR(builder.Resize(n));
        RAISE_STATUS_ERROR(builder.AppendValues(samples.data(), n));
        Array_ptr out;
        RAISE_STATUS_ERROR(builder.Finish(&out));
        return out;
    } else {
        using MatrixType = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        auto X_ptr = evidence_values.to_eigen<false, ArrowType>(this->evidence());
        MatrixType X = X_ptr->template cast<double>();
        
        if(X.rows() != n) throw std::invalid_argument("Evidence rows must match sample count n.");

        std::vector<CType> samples(n);

        int K = m_joint.num_components();
        int d_x = static_cast<int>(this->evidence().size());
        const auto& marg_means = m_marg.means();
        const auto& prior_weights = m_joint.mixture_weights();
        const auto& dofs = m_joint.degrees_of_freedom();

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::mt19937 rng_local{seed + static_cast<unsigned int>(tid)};
            std::uniform_real_distribution<double> unif(0.0, 1.0);
            std::normal_distribution<double> norm_dist(0.0, 1.0);

            #pragma omp for
            for(int i=0; i<n; ++i) {
                Eigen::VectorXd x = X.row(i);
                Eigen::VectorXd log_w(K);
                
                for(int k=0; k<K; ++k) {
                    Eigen::VectorXd diff = x - marg_means[k];
                    double mahalanobis = diff.dot(m_marg_prec[k] * diff);
                    double nu = dofs[k];
                    
                    // [FIXED] Included the pi normalization term required for exact relative weighting
                    double log_gamma = std::lgamma((nu + d_x)*0.5) - std::lgamma(nu*0.5);
                    double log_kern = -0.5 * (nu + d_x) * std::log(1.0 + mahalanobis / nu);
                    double log_pi_term = -0.5 * d_x * std::log(nu * util::pi<double>);
                    
                    log_w(k) = std::log(prior_weights(k)) - 0.5 * m_marg_logdet[k] + log_kern + log_gamma + log_pi_term;
                }

                double max_log = log_w.maxCoeff();
                double sum_exp = (log_w.array() - max_log).exp().sum();
                
                double target = unif(rng_local);
                double cumsum = 0.0;
                int chosen_k = K - 1;
                
                for(int k=0; k<K; ++k) {
                    double prob = std::exp(log_w(k) - max_log - std::log(sum_exp));
                    cumsum += prob;
                    if(target <= cumsum) {
                        chosen_k = k;
                        break;
                    }
                }

                double nu = dofs[chosen_k];
                Eigen::VectorXd diff = x - marg_means[chosen_k];
                double mahalanobis = diff.dot(m_marg_prec[chosen_k] * diff);

                double mu_y = m_cond_intercept[chosen_k](0) + m_cond_transform[chosen_k].row(0).dot(x);
                double scale_sq = m_cond_cov[chosen_k](0,0) * (nu + mahalanobis) / (nu + d_x);

                double nu_new = nu + d_x;
                std::chi_squared_distribution<double> chi_dist(nu_new);
                
                double z = norm_dist(rng_local);
                double v = chi_dist(rng_local);
                double t_val = z * std::sqrt(nu_new / v);
                
                samples[i] = static_cast<CType>(mu_y + std::sqrt(scale_sq) * t_val);
            }
        }

        arrow::NumericBuilder<ArrowType> builder;
        RAISE_STATUS_ERROR(builder.Resize(n));
        RAISE_STATUS_ERROR(builder.AppendValues(samples.data(), n));
        
        Array_ptr out;
        RAISE_STATUS_ERROR(builder.Finish(&out));
        return out;
    }
}

VectorXd CDPM::cdf(const DataFrame& df) const {
    check_fitted();
    auto type = df.same_type(m_variables);
    
    if (type->id() != m_training_type->id()) {
         throw std::invalid_argument("Data type of training and test datasets is different.");
    }

    switch (m_training_type->id()) {
        case arrow::Type::DOUBLE: return _cdf<arrow::DoubleType>(df);
        case arrow::Type::FLOAT: return _cdf<arrow::FloatType>(df);
        default: throw std::invalid_argument("Unsupported type.");
    }
}

template <typename ArrowType>
VectorXd CDPM::_cdf(const DataFrame& df) const {
    using MatrixType = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    auto combined_bitmap = df.combined_bitmap(m_variables);
    int num_rows = static_cast<int>(df.num_rows());
    
    auto data_matrix = df.to_eigen<false, ArrowType>(m_variables);
    MatrixType Data = data_matrix->template cast<double>();
    
    VectorXd results(num_rows);
    const uint8_t* bitmap_data = combined_bitmap ? combined_bitmap->data() : nullptr;

    int K = m_joint.num_components();
    const auto& prior_weights = m_joint.mixture_weights();
    const auto& dofs = m_joint.degrees_of_freedom();
    
    bool has_evidence = !this->evidence().empty();
    int d_x = has_evidence ? static_cast<int>(this->evidence().size()) : 0;
    
    const auto& marg_means = m_marg.means();
    
    #pragma omp parallel for
    for (int i = 0; i < num_rows; ++i) {
        if (bitmap_data && !util::bit_util::GetBit(bitmap_data, i)) {
            results(i) = util::nan<double>;
            continue;
        }

        double y = Data(i, 0);

        if (!has_evidence) {
            double cdf_val = 0.0;
            const auto& means = m_joint.means();
            const auto& covs = m_joint.covariances();

            for (int k = 0; k < K; ++k) {
                double mu = means[k](0);
                double sigma = std::sqrt(covs[k](0, 0));
                double nu = dofs[k];
                double t_score = (y - mu) / sigma;
                cdf_val += prior_weights(k) * student_t_cdf(t_score, nu);
            }
            results(i) = cdf_val;
        } 
        else {
            Eigen::VectorXd x = Data.row(i).tail(d_x);
            Eigen::VectorXd log_w(K);
            
            for (int k = 0; k < K; ++k) {
                Eigen::VectorXd diff = x - marg_means[k];
                double mahalanobis = diff.dot(m_marg_prec[k] * diff);
                double nu = dofs[k];

                // [FIXED] Included the pi normalization term required for exact relative weighting
                double log_gamma = std::lgamma((nu + d_x) * 0.5) - std::lgamma(nu * 0.5);
                double log_kern = -0.5 * (nu + d_x) * std::log(1.0 + mahalanobis / nu);
                double log_det = -0.5 * m_marg_logdet[k];
                double log_pi_term = -0.5 * d_x * std::log(nu * util::pi<double>);

                log_w(k) = std::log(prior_weights(k)) + log_gamma + log_det + log_kern + log_pi_term;
            }

            double max_log = log_w.maxCoeff();
            double sum_exp = (log_w.array() - max_log).exp().sum();

            double cdf_val = 0.0;
            for (int k = 0; k < K; ++k) {
                double weight = std::exp(log_w(k) - max_log - std::log(sum_exp));

                if (weight < 1e-9) continue;

                double mu_y = m_cond_intercept[k](0) + m_cond_transform[k].row(0).dot(x);
                
                Eigen::VectorXd diff = x - marg_means[k];
                double mahalanobis = diff.dot(m_marg_prec[k] * diff);
                double nu = dofs[k];
                
                double scale_sq = m_cond_cov[k](0, 0) * (nu + mahalanobis) / (nu + d_x);
                double scale = std::sqrt(scale_sq);

                double nu_cond = nu + d_x;

                double t_score = (y - mu_y) / scale;
                cdf_val += weight * student_t_cdf(t_score, nu_cond);
            }
            results(i) = cdf_val;
        }
    }

    return results;
}

std::string CDPM::ToString() const {
    std::stringstream ss;
    ss << "CDPM(" << m_variables[0];
    if (!this->evidence().empty()) {
        ss << " | " << m_variables[1];
        for (size_t i = 2; i < m_variables.size(); ++i) {
            ss << ", " << m_variables[i];
        }
    }
    ss << ")";
    return ss.str();
}

py::tuple CDPM::__getstate__() const {
    return py::make_tuple();
}

// Return CDPM object, not tuple
CDPM CDPM::__setstate__(py::tuple&) {
    return CDPM();
}

} // namespace factors::continuous
