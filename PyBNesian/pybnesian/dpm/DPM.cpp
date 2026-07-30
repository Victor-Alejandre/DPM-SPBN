#include <dpm/DPM.hpp>
#include <arrow/python/helpers.h>
#include <cmath>
#include <omp.h> 

namespace dpm {

DataFrame DPM::training_data() const {
    check_fitted();
    switch (m_training_type->id()) {
        case Type::DOUBLE: return _training_data<arrow::DoubleType>();
        case Type::FLOAT: return _training_data<arrow::FloatType>();
        default: throw std::invalid_argument("Unreachable code.");
    }
}

template <typename ArrowType>
DataFrame DPM::_training_data() const {
    using CType = typename ArrowType::c_type;
    using VectorType = Eigen::Matrix<CType, Eigen::Dynamic, 1>;
    arrow::NumericBuilder<ArrowType> builder;

    auto& opencl = OpenCLConfig::get();
    VectorType tmp_buffer(N * m_variables.size());
    opencl.read_from_buffer(tmp_buffer.data(), m_training, N * m_variables.size());

    std::vector<Array_ptr> columns;
    arrow::SchemaBuilder b(arrow::SchemaBuilder::ConflictPolicy::CONFLICT_ERROR);
    for (size_t i = 0; i < m_variables.size(); ++i) {
        auto status = builder.Resize(N);
        RAISE_STATUS_ERROR(builder.AppendValues(tmp_buffer.data() + i * N, N));

        Array_ptr out;
        RAISE_STATUS_ERROR(builder.Finish(&out));

        columns.push_back(out);
        builder.Reset();

        auto f = arrow::field(m_variables[i], out->type());
        RAISE_STATUS_ERROR(b.AddField(f));
    }

    RAISE_RESULT_ERROR(auto schema, b.Finish())

    auto rb = arrow::RecordBatch::Make(schema, N, columns);
    return DataFrame(rb);
}

void DPM::fit(const DataFrame& df) {
    m_training_type = df.same_type(m_variables);
    bool contains_null = df.null_count(m_variables) > 0;

    switch (m_training_type->id()) {
        case Type::DOUBLE:
            if (contains_null) _fit<arrow::DoubleType, true>(df);
            else _fit<arrow::DoubleType, false>(df);
            break;
        case Type::FLOAT:
            if (contains_null) _fit<arrow::FloatType, true>(df);
            else _fit<arrow::FloatType, false>(df);
            break;
        default:
            throw std::invalid_argument("Wrong data type to fit DPM. [double] or [float] data is expected.");
    }

    m_fitted = true;
}

template <typename ArrowType, bool contains_null>
void DPM::_fit(const DataFrame& df) {
    using CType = typename ArrowType::c_type;
    auto d = m_variables.size();

    // 1. Run inference (Calculates parameters on CPU)
    m_inference_method->infer(df, m_variables);

    // 2. Retrieve CPU results (These are now the EXACT PREDICTIVE parameters from CAVI!)
    m_means = m_inference_method->means();
    m_covariances = m_inference_method->covariances();
    m_mixture_weights = m_inference_method->mixture_weights();
    m_degrees_of_freedom = m_inference_method->degrees_of_freedom();
    
    m_num_components = m_mixture_weights.size();

    auto& opencl = OpenCLConfig::get();
    std::vector<CType> all_cholesky(m_num_components * d * d);
    std::vector<CType> lognorm_consts_cpu(m_num_components);

    #pragma omp parallel for
    for (int comp = 0; comp < m_num_components; ++comp) {
        // This is v_pred!
        double nu = m_degrees_of_freedom[comp];

        auto llt = m_covariances[comp].llt();
        auto llt_matrix = llt.matrixLLT();
        
        double log_det = 2.0 * llt_matrix.diagonal().array().log().sum();
        double lognorm_const = std::lgamma((nu + d) * 0.5) 
                               - std::lgamma(nu * 0.5)
                               - 0.5 * d * std::log(nu * util::pi<double>)
                               - 0.5 * log_det
                               + std::log(m_mixture_weights(comp));
        
        lognorm_consts_cpu[comp] = static_cast<CType>(lognorm_const);

        if constexpr (std::is_same_v<CType, double>) {
            std::copy(llt_matrix.data(), llt_matrix.data() + d * d, all_cholesky.data() + comp * d * d);
        } else {
            using MatrixType = Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic>;
            MatrixType casted_cholesky = llt_matrix.template cast<CType>();
            std::copy(casted_cholesky.data(), casted_cholesky.data() + d * d, all_cholesky.data() + comp * d * d);
        }
    }
    
    m_lognorm_consts = opencl.copy_to_buffer<CType>(lognorm_consts_cpu.data(), m_num_components);
    m_cholesky_buffer = opencl.copy_to_buffer<CType>(all_cholesky.data(), m_num_components * d * d);

    // 3. Store Learnt Means (TRANSPOSED to Dimension-Major)
    std::vector<CType> means_dim_major(m_num_components * d);
    #pragma omp parallel for
    for (int i = 0; i < d; ++i) { 
        for (int comp = 0; comp < m_num_components; ++comp) { 
            CType val;
            if constexpr (std::is_same_v<CType, double>) val = m_means[comp](i);
            else val = static_cast<CType>(m_means[comp](i));
            means_dim_major[i * m_num_components + comp] = val;
        }
    }
    m_learnt_means = opencl.copy_to_buffer<CType>(means_dim_major.data(), m_num_components * d);

    // 4. Store Degrees of Freedom (v_pred) to OpenCL buffer
    std::vector<CType> dof_cpu(m_num_components);
    for (int i = 0; i < m_num_components; ++i) {
        dof_cpu[i] = static_cast<CType>(m_degrees_of_freedom[i]);
    }
    m_dof_buffer = opencl.copy_to_buffer<CType>(dof_cpu.data(), m_num_components);

    // 5. Store Training Data
    N = df->num_rows();
    auto training_matrix = df.to_eigen<false, ArrowType, contains_null>(m_variables);
    m_training = opencl.copy_to_buffer(training_matrix->data(), N * d);
}

// Manual Fit
template <typename ArrowType, typename EigenMatrix>
void DPM::fit(const std::vector<EigenMatrix>& means,
              const std::vector<EigenMatrix>& covariances,
              const Eigen::VectorXd& mixture_weights,
              const std::vector<double>& degrees_of_freedom,
              cl::Buffer training_data,
              std::shared_ptr<arrow::DataType> training_type,
              int training_instances) {
    using CType = typename ArrowType::c_type;

    int num_components = means.size();
    int d = m_variables.size();

    m_means.clear();
    m_covariances.clear();
    for(size_t i=0; i<means.size(); ++i) {
        m_means.push_back(means[i].template cast<double>());
        m_covariances.push_back(covariances[i].template cast<double>());
    }
    
    m_num_components = num_components;
    m_mixture_weights = mixture_weights;
    m_degrees_of_freedom = degrees_of_freedom;

    auto& opencl = OpenCLConfig::get();
    std::vector<CType> all_cholesky(num_components * d * d);
    std::vector<CType> lognorm_consts_cpu(num_components);

    #pragma omp parallel for
    for (int comp = 0; comp < num_components; ++comp) {
        double nu = m_degrees_of_freedom[comp];

        auto llt_cov = covariances[comp].llt();
        auto cholesky = llt_cov.matrixLLT();
        
        double log_det = 2.0 * cholesky.diagonal().array().log().sum();
        double lognorm_const = std::lgamma((nu + d) * 0.5) 
                               - std::lgamma(nu * 0.5)
                               - 0.5 * d * std::log(nu * util::pi<double>)
                               - 0.5 * log_det
                               + std::log(m_mixture_weights(comp));
        
        lognorm_consts_cpu[comp] = static_cast<CType>(lognorm_const);

        if constexpr (std::is_same_v<CType, double>) {
            std::copy(cholesky.data(), cholesky.data() + d * d, all_cholesky.data() + comp * d * d);
        } else {
            using MatrixType = Eigen::Matrix<CType, Eigen::Dynamic, Eigen::Dynamic>;
            MatrixType casted_cholesky = cholesky.template cast<CType>();
            std::copy(casted_cholesky.data(), casted_cholesky.data() + d * d, all_cholesky.data() + comp * d * d);
        }
    }

    m_lognorm_consts = opencl.copy_to_buffer<CType>(lognorm_consts_cpu.data(), num_components);
    m_cholesky_buffer = opencl.copy_to_buffer<CType>(all_cholesky.data(), num_components * d * d);

    std::vector<CType> means_dim_major(num_components * d);
    #pragma omp parallel for
    for (int i = 0; i < d; ++i) {
        for (int comp = 0; comp < num_components; ++comp) {
             CType val;
             if constexpr (std::is_same_v<CType, double>) val = means[comp](i);
             else val = static_cast<CType>(means[comp](i));
             means_dim_major[i * num_components + comp] = val;
        }
    }
    m_learnt_means = opencl.copy_to_buffer<CType>(means_dim_major.data(), num_components * d);

    std::vector<CType> dof_cpu(num_components);
    for (int i = 0; i < num_components; ++i) {
        dof_cpu[i] = static_cast<CType>(degrees_of_freedom[i]);
    }
    m_dof_buffer = opencl.copy_to_buffer<CType>(dof_cpu.data(), num_components);

    m_training = training_data;
    m_training_type = training_type;
    N = training_instances;
    m_fitted = true;
}

VectorXd DPM::logl(const DataFrame& df) const {
    check_fitted();
    auto type = df.same_type(m_variables);
    if (type->id() != m_training_type->id()) throw std::invalid_argument("Data type mismatch.");

    switch (type->id()) {
        case Type::DOUBLE: return _logl<arrow::DoubleType>(df);
        case Type::FLOAT: return _logl<arrow::FloatType>(df);
        default: throw std::runtime_error("Unreachable code.");
    }
}

template <typename ArrowType>
VectorXd DPM::_logl(const DataFrame& df) const {
    using CType = typename ArrowType::c_type;
    using VectorType = Eigen::Matrix<CType, Eigen::Dynamic, 1>;

    auto& opencl = OpenCLConfig::get();
    auto logl_buff = logl_buffer<ArrowType>(df);
    
    if (df.null_count(m_variables) > 0) {
        auto bitmap = df.combined_bitmap(m_variables);
        auto m = df.valid_rows(m_variables);
        VectorType read_data(m);
        opencl.read_from_buffer(read_data.data(), logl_buff, m);

        VectorXd res(df->num_rows());
        auto bitmap_data = bitmap->data();
        for (int i = 0, k = 0; i < df->num_rows(); ++i) {
            if (util::bit_util::GetBit(bitmap_data, i)) res(i) = static_cast<double>(read_data[k++]);
            else res(i) = util::nan<double>;
        }
        return res;
    } else {
        VectorType read_data(df->num_rows());
        opencl.read_from_buffer(read_data.data(), logl_buff, df->num_rows());
        
        if constexpr (!std::is_same_v<CType, double>) return read_data.template cast<double>();
        else return read_data;
    }
}

double DPM::slogl(const DataFrame& df) const {
    check_fitted();
    auto type = df.same_type(m_variables);
    switch (type->id()) {
        case Type::DOUBLE: return _slogl<arrow::DoubleType>(df);
        case Type::FLOAT: return _slogl<arrow::FloatType>(df);
        default: throw std::runtime_error("Unreachable code.");
    }
}

template <typename ArrowType>
double DPM::_slogl(const DataFrame& df) const {
    using CType = typename ArrowType::c_type;
    auto& opencl = OpenCLConfig::get();
    auto logl_buff = (df.null_count(m_variables) == 0) ? logl_buffer<ArrowType>(df) : logl_buffer<ArrowType>(df, df.combined_bitmap(m_variables));
    
    int m = (df.null_count(m_variables) == 0) ? df->num_rows() : df.valid_rows(m_variables);
    
    auto buffer_sum = opencl.sum1d<ArrowType>(logl_buff, m);
    CType result = 0;
    opencl.read_from_buffer(&result, buffer_sum, 1);
    return static_cast<double>(result);
}

template <typename ArrowType>
cl::Buffer DPM::logl_buffer(const DataFrame& df) const {
    auto& opencl = OpenCLConfig::get();
    auto test_matrix = df.to_eigen<false, ArrowType>(m_variables);
    auto m = test_matrix->rows();
    auto test_buffer = opencl.copy_to_buffer(test_matrix->data(), m * m_variables.size());

    if (m_variables.size() == 1) return _logl_impl<ArrowType, UnivariateDPM>(test_buffer, m);
    else return _logl_impl<ArrowType, MultivariateDPM>(test_buffer, m);
}

template <typename ArrowType>
cl::Buffer DPM::logl_buffer(const DataFrame& df,const Buffer_ptr& bitmap) const {
    auto& opencl = OpenCLConfig::get();
    auto test_matrix = df.to_eigen<false, ArrowType>(bitmap, m_variables);
    auto m = test_matrix->rows();
    auto test_buffer = opencl.copy_to_buffer(test_matrix->data(), m * m_variables.size());

    if (m_variables.size() == 1) return _logl_impl<ArrowType, UnivariateDPM>(test_buffer, m);
    else return _logl_impl<ArrowType, MultivariateDPM>(test_buffer, m);
}

template <typename ArrowType>
py::tuple DPM::__getstate__() const {
    using CType = typename ArrowType::c_type;
    using VectorType = Eigen::Matrix<CType, Eigen::Dynamic, 1>;

    VectorType training_data, lognorm_export, cholesky_export, learnt_means_export;
    Eigen::VectorXd mixture_weights_export;
    std::vector<Eigen::VectorXd> means_export;
    std::vector<Eigen::MatrixXd> covariances_export;
    
    int N_export = -1;
    int training_type = -1;
    int num_components_export = -1;

    if (m_fitted) {
        auto& opencl = OpenCLConfig::get();
        size_t d = m_variables.size();

        training_data.resize(N * d);
        opencl.read_from_buffer(training_data.data(), m_training, N * d);

        lognorm_export.resize(m_num_components);
        opencl.read_from_buffer(lognorm_export.data(), m_lognorm_consts, m_num_components);

        cholesky_export.resize(m_num_components * d * d);
        opencl.read_from_buffer(cholesky_export.data(), m_cholesky_buffer, m_num_components * d * d);

        learnt_means_export.resize(m_num_components * d);
        opencl.read_from_buffer(learnt_means_export.data(), m_learnt_means, m_num_components * d);

        mixture_weights_export = m_mixture_weights;
        means_export = m_means;
        covariances_export = m_covariances;

        N_export = N;
        training_type = static_cast<int>(m_training_type->id());
        num_components_export = m_num_components;
    }

    return py::make_tuple(m_variables, m_fitted, m_inference_method,
                          training_data, lognorm_export, cholesky_export, learnt_means_export,
                          mixture_weights_export, means_export, covariances_export,
                          N_export, training_type, num_components_export, m_degrees_of_freedom);
}

py::tuple DPM::__getstate__() const {
    switch (m_training_type->id()) {
        case Type::DOUBLE: return __getstate__<arrow::DoubleType>();
        case Type::FLOAT: return __getstate__<arrow::FloatType>();
        default: return __getstate__<arrow::DoubleType>();
    }
}

DPM DPM::__setstate__(py::tuple& t) {
    if (t.size() != 14) throw std::runtime_error("Not valid DPM tuple (size mismatch).");

    DPM dpm(t[0].cast<std::vector<std::string>>());
    dpm.m_fitted = t[1].cast<bool>();
    dpm.m_inference_method = t[2].cast<std::shared_ptr<InferenceMethod>>();

    if (dpm.m_fitted) {
        dpm.N = static_cast<size_t>(t[10].cast<int>());
        dpm.m_training_type = pyarrow::GetPrimitiveType(static_cast<arrow::Type::type>(t[11].cast<int>()));
        dpm.m_num_components = t[12].cast<int>();

        auto& opencl = OpenCLConfig::get();
        size_t d = dpm.m_variables.size();

        // Deserialize the CPU vector for degrees of freedom (This is inherently v_pred!)
        dpm.m_degrees_of_freedom = t[13].cast<std::vector<double>>();

        switch (dpm.m_training_type->id()) {
            case Type::DOUBLE: {
                auto train = t[3].cast<Eigen::VectorXd>();
                auto logn = t[4].cast<Eigen::VectorXd>();
                auto chol = t[5].cast<Eigen::VectorXd>();
                auto lmeans = t[6].cast<Eigen::VectorXd>();

                dpm.m_training = opencl.copy_to_buffer(train.data(), dpm.N * d);
                dpm.m_lognorm_consts = opencl.copy_to_buffer(logn.data(), dpm.m_num_components);
                dpm.m_cholesky_buffer = opencl.copy_to_buffer(chol.data(), dpm.m_num_components * d * d);
                dpm.m_learnt_means = opencl.copy_to_buffer(lmeans.data(), dpm.m_num_components * d);

                // Deserialize DOF: Keep as double for DoubleType copy_to_buffer!
                std::vector<double> dof_vec = t[13].cast<std::vector<double>>();
                std::vector<double> dof_cpu(dof_vec.begin(), dof_vec.end());
                dpm.m_dof_buffer = opencl.copy_to_buffer(dof_cpu.data(), dpm.m_num_components);
                
                dpm.m_mixture_weights = t[7].cast<Eigen::VectorXd>();
                break;
            }
            case Type::FLOAT: {
                auto train = t[3].cast<Eigen::VectorXf>();
                auto logn = t[4].cast<Eigen::VectorXf>();
                auto chol = t[5].cast<Eigen::VectorXf>();
                auto lmeans = t[6].cast<Eigen::VectorXf>();
                auto weights_f = t[7].cast<Eigen::VectorXf>();
                
                dpm.m_training = opencl.copy_to_buffer(train.data(), dpm.N * d);
                dpm.m_lognorm_consts = opencl.copy_to_buffer(logn.data(), dpm.m_num_components);
                dpm.m_cholesky_buffer = opencl.copy_to_buffer(chol.data(), dpm.m_num_components * d * d);
                dpm.m_learnt_means = opencl.copy_to_buffer(lmeans.data(), dpm.m_num_components * d);

                // Deserialize DOF: Safe cast to float for FloatType copy_to_buffer
                std::vector<double> dof_vec = t[13].cast<std::vector<double>>();
                std::vector<float> dof_cpu(dof_vec.begin(), dof_vec.end());
                dpm.m_dof_buffer = opencl.copy_to_buffer(dof_cpu.data(), dpm.m_num_components);

                dpm.m_mixture_weights.resize(dpm.m_num_components);
                for(int i=0; i<dpm.m_num_components; ++i) dpm.m_mixture_weights(i) = static_cast<double>(weights_f(i));
                break;
            }
            default: throw std::runtime_error("Unsupported Arrow type.");
        }

        dpm.m_means = t[8].cast<std::vector<Eigen::VectorXd>>();
        dpm.m_covariances = t[9].cast<std::vector<Eigen::MatrixXd>>();
    }
    return dpm;
}

template void DPM::fit<arrow::DoubleType, Eigen::MatrixXd>(
    const std::vector<Eigen::MatrixXd>&, 
    const std::vector<Eigen::MatrixXd>&, 
    const Eigen::VectorXd&, 
    const std::vector<double>&, 
    cl::Buffer, 
    std::shared_ptr<arrow::DataType>, 
    int
);

template void DPM::fit<arrow::FloatType, Eigen::MatrixXd>(
    const std::vector<Eigen::MatrixXd>&, 
    const std::vector<Eigen::MatrixXd>&, 
    const Eigen::VectorXd&, 
    const std::vector<double>&, 
    cl::Buffer, 
    std::shared_ptr<arrow::DataType>, 
    int
);

} // namespace dpm
