#ifndef PYBNESIAN_DPM_DPM_HPP
#define PYBNESIAN_DPM_DPM_HPP

#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <opencl/opencl_config.hpp>
#include <util/math_constants.hpp>
#include <util/pickle.hpp>
#include <dpm/CAVI_CPU.hpp>
#include <dpm/InferenceMethod.hpp>
#include <Eigen/Dense>

using opencl::OpenCLConfig, opencl::OpenCL_kernel_traits;

namespace dpm {

// =================================================================================================
// 1. Univariate DPM Strategy
// =================================================================================================
struct UnivariateDPM {
    template <typename ArrowType>
    static void execute_logl_mat(const cl::Buffer& training_vec,
                                 const unsigned int training_length,
                                 const cl::Buffer& test_vec,
                                 const unsigned int /* test_physical_rows */,
                                 const unsigned int test_offset,
                                 const unsigned int test_length,
                                 const unsigned int, // dim (unused in 1D)
                                 const cl::Buffer& cholesky,
                                 const cl::Buffer& lognorm_const,
                                 const cl::Buffer& degrees_of_freedom,
                                 cl::Buffer& output_mat) {
        auto& opencl = OpenCLConfig::get();
        auto& k_logl = opencl.kernel(OpenCL_kernel_traits<ArrowType>::logl_values_1d_mat_dpm);
        
        k_logl.setArg(0, training_vec);
        k_logl.setArg(1, training_length);
        k_logl.setArg(2, test_vec);
        k_logl.setArg(3, test_offset);         
        k_logl.setArg(4, test_length);         
        k_logl.setArg(5, cholesky); 
        k_logl.setArg(6, lognorm_const);
        k_logl.setArg(7, degrees_of_freedom);
        k_logl.setArg(8, output_mat);

        auto& queue = opencl.queue();
        RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
            k_logl, cl::NullRange, cl::NDRange(training_length * test_length), cl::NullRange));
    }
};

// =================================================================================================
// 2. Multivariate DPM Strategy
// =================================================================================================
struct MultivariateDPM {
    template <typename ArrowType>
    static void execute_logl_mat(const cl::Buffer& training_vec,
                                 const unsigned int training_rows, // num_components
                                 const cl::Buffer& test_vec,
                                 const unsigned int test_physical_rows, // Stride
                                 const unsigned int test_offset,
                                 const unsigned int test_length,   // Chunk size
                                 const unsigned int matrices_cols, // D
                                 const cl::Buffer& cholesky,
                                 const cl::Buffer& lognorm_const,
                                 const cl::Buffer& degrees_of_freedom,
                                 cl::Buffer& output_mat) {
        auto& opencl = OpenCLConfig::get();
        auto& k_fused = opencl.kernel(OpenCL_kernel_traits<ArrowType>::logl_multivariate_fused_local);
        
        // 1. Set Arguments
        k_fused.setArg(0, training_vec);
        k_fused.setArg(1, training_rows);       
        k_fused.setArg(2, test_vec);
        k_fused.setArg(3, test_offset);         
        k_fused.setArg(4, test_physical_rows);  
        k_fused.setArg(5, cholesky);
        k_fused.setArg(6, lognorm_const);
        k_fused.setArg(7, degrees_of_freedom);
        k_fused.setArg(8, output_mat);
        k_fused.setArg(9, matrices_cols);       

        // 2. Calculate Resource Limits
        size_t elem_size = sizeof(typename ArrowType::c_type);
        size_t bytes_per_thread = matrices_cols * elem_size;
        
        auto& device = opencl.device();

        // Get hardware limit (e.g., 1024)
        size_t max_wg_size = 0;
        device.getInfo(CL_DEVICE_MAX_WORK_GROUP_SIZE, &max_wg_size);

        // Get kernel-specific limit (e.g., 256 due to register usage)
        size_t kernel_wg_limit = 0;
        k_fused.getWorkGroupInfo(device, CL_KERNEL_WORK_GROUP_SIZE, &kernel_wg_limit);

        // Get local memory limit
        cl_ulong local_mem_ulong = 0;
        device.getInfo(CL_DEVICE_LOCAL_MEM_SIZE, &local_mem_ulong);
        size_t max_local_mem = static_cast<size_t>(local_mem_ulong);
        
        size_t available_local = (max_local_mem > 1024) ? max_local_mem - 1024 : max_local_mem;
        size_t max_threads_by_mem = (bytes_per_thread > 0) ? available_local / bytes_per_thread : 1;
        
        // 3. Determine Safe Work Group Size
        size_t wg_size = std::min({max_wg_size, kernel_wg_limit, max_threads_by_mem});
        
        // Clamp to preferred max (256)
        if (wg_size >= 256) wg_size = 256;
        else if (wg_size >= 128) wg_size = 128;
        else if (wg_size >= 64) wg_size = 64;
        else if (wg_size >= 32) wg_size = 32; 
        
        // 4. Adjust WG Size for Divisibility
        size_t global_size = training_rows * test_length;

        while (wg_size > 1 && (global_size % wg_size != 0)) {
            wg_size /= 2;
        }

        // Final safety check against Local Memory usage
        if (wg_size * bytes_per_thread > available_local) {
            wg_size = 1;
        }

        k_fused.setArg(10, cl::Local(wg_size * bytes_per_thread));

        auto& queue = opencl.queue();
        RAISE_ENQUEUEKERNEL_ERROR(queue.enqueueNDRangeKernel(
            k_fused, cl::NullRange, cl::NDRange(global_size), cl::NDRange(wg_size)));
    }
};

// =================================================================================================
// 3. DPM Class
// =================================================================================================
class DPM {
public:
    DPM() : m_variables(), m_fitted(false), m_inference_method(std::make_shared<CAVI>()), 
            m_means(), m_covariances(), m_degrees_of_freedom(), m_cholesky_buffer(), m_training(), 
            m_lognorm_consts(), m_learnt_means(), m_num_components(0), N(0), 
            m_mixture_weights(), m_training_type(arrow::float64()) {}

    DPM(std::vector<std::string> variables) : DPM(variables, std::make_shared<CAVI>()) {}

    DPM(std::vector<std::string> variables, std::shared_ptr<InferenceMethod> inference_method)
        : m_variables(variables), m_fitted(false), m_inference_method(inference_method),
          m_means(), m_covariances(), m_degrees_of_freedom(), m_cholesky_buffer(), m_training(),
          m_lognorm_consts(), m_learnt_means(), m_num_components(0), N(0),
          m_mixture_weights(), m_training_type(arrow::float64()) {
        if (inference_method == nullptr) throw std::invalid_argument("Inference method cannot be null");
        if (m_variables.empty()) throw std::invalid_argument("Cannot create a DPM model with 0 variables");
    }

    const std::vector<std::string>& variables() const { return m_variables; }
    const Eigen::VectorXd& mixture_weights() const { return m_mixture_weights; }
    const std::vector<double>& degrees_of_freedom() const { return m_degrees_of_freedom; }
    const std::vector<Eigen::VectorXd>& means() const { return m_means; }
    const std::vector<Eigen::MatrixXd>& covariances() const { return m_covariances; }
    int num_components() const { return m_num_components; }
    const cl::Buffer& lognorm_consts() const { return m_lognorm_consts; }

    void fit(const DataFrame& df);

    template <typename ArrowType, typename EigenMatrix>
    void fit(const std::vector<EigenMatrix>& means,
              const std::vector<EigenMatrix>& covariances,
              const Eigen::VectorXd& mixture_weights,
              const std::vector<double>& degrees_of_freedom,
              cl::Buffer training_data,
              std::shared_ptr<arrow::DataType> training_type,
              int training_instances);

    cl::Buffer& training_buffer() { return m_learnt_means; }
    const cl::Buffer& training_buffer() const { return m_learnt_means; }
    cl::Buffer& cholesky_buffer() { return m_cholesky_buffer; }
    const cl::Buffer& cholesky_buffer() const { return m_cholesky_buffer; }
    DataFrame training_data() const;
    int num_instances() const { check_fitted(); return N; }
    int num_variables() const { return m_variables.size(); }
    bool fitted() const { return m_fitted; }
    std::shared_ptr<arrow::DataType> data_type() const { check_fitted(); return m_training_type; }

    VectorXd logl(const DataFrame& df) const;

    template <typename ArrowType>
    cl::Buffer logl_buffer(const DataFrame& df) const;
    
    // RESTORED CONST
    template <typename ArrowType>
    cl::Buffer logl_buffer(const DataFrame& df, const Buffer_ptr& bitmap) const;

    double slogl(const DataFrame& df) const;
    void save(const std::string name) { util::save_object(*this, name); }

    py::tuple __getstate__() const;
    static DPM __setstate__(py::tuple& t);
    static DPM __setstate__(py::tuple&& t) { return __setstate__(t); }

private:
    void check_fitted() const;
    template <typename ArrowType>
    DataFrame _training_data() const;
    template <typename ArrowType, bool contains_null>
    void _fit(const DataFrame& df);
    template <typename ArrowType>
    VectorXd _logl(const DataFrame& df) const;
    template <typename ArrowType>
    double _slogl(const DataFrame& df) const;
    template <typename ArrowType, typename DPMType>
    cl::Buffer _logl_impl(cl::Buffer& test_buffer, int m) const;
    template <typename ArrowType>
    py::tuple __getstate__() const;

    cl::Buffer m_training;
    cl::Buffer m_lognorm_consts;
    cl::Buffer m_cholesky_buffer;
    cl::Buffer m_learnt_means;
    cl::Buffer m_dof_buffer;

    std::vector<std::string> m_variables;
    bool m_fitted;
    std::vector<Eigen::VectorXd> m_means;
    std::vector<Eigen::MatrixXd> m_covariances;
    std::vector<double> m_degrees_of_freedom;
    int m_num_components;
    size_t N;
    Eigen::VectorXd m_mixture_weights;
    std::shared_ptr<arrow::DataType> m_training_type;
    std::shared_ptr<InferenceMethod> m_inference_method;
};

inline void DPM::check_fitted() const {
    if (!fitted()) throw std::invalid_argument("DPM factor not fitted.");
}

template <typename ArrowType, typename DPMType>
cl::Buffer DPM::_logl_impl(cl::Buffer& test_buffer, int m) const {
    using CType = typename ArrowType::c_type;
    auto d = m_variables.size();
    auto& opencl = OpenCLConfig::get();
    auto res = opencl.new_buffer<CType>(m);

    auto& device = opencl.device();
    static size_t max_global_mem = 0;
    if (max_global_mem == 0) {
        try {
            max_global_mem = device.template getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
        } catch (...) {
            max_global_mem = 1024 * 1024 * 1024; 
        }
    }

    size_t elem_size = sizeof(CType);
    size_t mat_logls_per_elem = m_num_components; 
    size_t max_bytes = max_global_mem / 4;
    size_t bytes_per_point = elem_size * mat_logls_per_elem;

    int estimated_chunk_size = static_cast<int>(max_bytes / bytes_per_point);
    constexpr int max_safe_chunk = 32768;
    constexpr int min_safe_chunk = 4096;
    int chunk_size = std::clamp(estimated_chunk_size, min_safe_chunk, std::min(max_safe_chunk, m));
    int allocated_m = std::min(m, chunk_size);

    auto iterations = static_cast<int>(std::ceil(static_cast<double>(m) / static_cast<double>(allocated_m)));
    auto mat_logls = opencl.new_buffer<CType>(m_num_components * allocated_m);
    
    int stride = m; 

    for (auto i = 0; i < iterations; ++i) {
        int current_offset = i * allocated_m;
        int current_chunk = (i == iterations - 1) ? (m - current_offset) : allocated_m;
        
        DPMType::template execute_logl_mat<ArrowType>(m_learnt_means,
                                                      m_num_components,
                                                      test_buffer,
                                                      stride,
                                                      current_offset, 
                                                      current_chunk,   
                                                      d,
                                                      m_cholesky_buffer,
                                                      m_lognorm_consts,
                                                      m_dof_buffer,
                                                      mat_logls);
                                                      
        opencl.logsumexp_cols_offset<ArrowType>(mat_logls, m_num_components, current_chunk, res, current_offset);
    }

    return res;
}

}  // namespace dpm

#endif  // PYBNESIAN_DPM_DPM_HPP