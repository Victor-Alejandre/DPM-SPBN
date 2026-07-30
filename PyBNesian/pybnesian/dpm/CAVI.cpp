#include <dpm/CAVI.hpp>
#include <dpm/NormalReferenceRule.hpp>
#include <util/math_constants.hpp>
#include <util/vech_ops.hpp>
#include <nlopt.hpp>

using Eigen::LLT;
using opencl::OpenCLConfig, opencl::OpenCL_kernel_traits;

namespace dpm {

template <typename ArrowType, bool contains_null>
cl::Buffer CAVI::_copy_training_data(const DataFrame& df, const std::vector<std::string>& variables) const {
    auto training_data = df.to_eigen<false, ArrowType, contains_null>(variables);
    auto& opencl = OpenCLConfig::get();
    return opencl.copy_to_buffer(training_data->data(), training_data->rows() * variables.size());
}

cl::Buffer CAVI::_copy_training_data(const DataFrame& df, const std::vector<std::string>& variables) const {
    bool contains_null = df.null_count(variables) > 0;
    switch (m_training_type->id()) {
        case Type::DOUBLE: {
            if (contains_null)
                return _copy_training_data<arrow::DoubleType, true>(df, variables);
            else
                return _copy_training_data<arrow::DoubleType, false>(df, variables);
            break;
        }
        case Type::FLOAT: {
            if (contains_null)
                return _copy_training_data<arrow::FloatType, true>(df, variables);
            else
                return _copy_training_data<arrow::FloatType, false>(df, variables);
            break;
        }
        default:
            throw std::invalid_argument("Wrong data type for CAVI. [double] or [float] data is expected.");
    }
}

}  // namespace dpm