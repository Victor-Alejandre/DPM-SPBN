#ifndef PYBNESIAN_FACTORS_CONTINUOUS_CDPM_HPP
#define PYBNESIAN_FACTORS_CONTINUOUS_CDPM_HPP

#include <random>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <dataset/dataset.hpp>
#include <factors/factors.hpp>
#include <factors/discrete/DiscreteAdaptator.hpp>
#include <dpm/DPM.hpp>
#include <opencl/opencl_config.hpp>
#include <util/math_constants.hpp>

namespace py = pybind11;
namespace pyarrow = arrow::py;
using dataset::DataFrame;
using Eigen::VectorXd, Eigen::VectorXi, Eigen::MatrixXd;
using factors::FactorType, factors::discrete::DiscreteAdaptator;
using dpm::DPM;
using opencl::OpenCLConfig, opencl::OpenCL_kernel_traits;

// Forward declare kde::BandwidthSelector so the compiler understands the type 
namespace kde {
    class BandwidthSelector;
}

namespace factors::continuous {

class CDPMType : public FactorType {
public:
    CDPMType(const CDPMType&) = delete;
    void operator=(const CDPMType&) = delete;

    static std::shared_ptr<CDPMType> get() {
        static std::shared_ptr<CDPMType> singleton = std::shared_ptr<CDPMType>(new CDPMType);
        return singleton;
    }

    static CDPMType& get_ref() {
        static CDPMType& ref = *CDPMType::get();
        return ref;
    }

    std::shared_ptr<Factor> new_factor(const BayesianNetworkBase&,
                                       const std::string&,
                                       const std::vector<std::string>&,
                                       py::args = py::args{},
                                       py::kwargs = py::kwargs{}) const override;
    
    std::shared_ptr<Factor> new_factor(const ConditionalBayesianNetworkBase&,
                                       const std::string&,
                                       const std::vector<std::string>&,
                                       py::args = py::args{},
                                       py::kwargs = py::kwargs{}) const override;

    // [FIX] Only implementing the version declared in FactorType (BayesianNetworkBase).
    // The ConditionalBayesianNetworkBase version does not exist in the base class.
    std::shared_ptr<Factor> new_factor_wbm(const BayesianNetworkBase&,
                                           const std::string&,
                                           const std::vector<std::string>&,
                                           const std::shared_ptr<kde::BandwidthSelector>,
                                           py::args = py::args{},
                                           py::kwargs = py::kwargs{}) const override {
        throw std::runtime_error("new_factor_wbm functionality is not available for CDPM factors.");
    }

    std::string ToString() const override { return "CDPMFactor"; }

    py::tuple __getstate__() const override { return py::make_tuple(); }

    static std::shared_ptr<CDPMType> __setstate__(py::tuple&) { return CDPMType::get(); }

private:
    CDPMType() { m_hash = reinterpret_cast<std::uintptr_t>(this); }
};

class CDPM : public Factor {
public:
    using FactorTypeClass = CDPMType;

    CDPM() = default;
    
    CDPM(std::string variable, std::vector<std::string> evidence);
    CDPM(std::string variable, std::vector<std::string> evidence, std::shared_ptr<dpm::InferenceMethod> inference_method);

    std::shared_ptr<FactorType> type() const override { return CDPMType::get(); }
    FactorType& type_ref() const override { return CDPMType::get_ref(); }

    std::shared_ptr<arrow::DataType> data_type() const override {
        check_fitted();
        return m_training_type;
    }

    int num_instances() const {
        check_fitted();
        return static_cast<int>(N);
    }

    DPM& dpm_joint() { check_fitted(); return m_joint; }
    DPM& dpm_marg() { check_fitted(); return m_marg; }

    bool fitted() const override { return m_fitted; }

    void fit(const DataFrame& df) override;
    VectorXd logl(const DataFrame& df) const override;
    double slogl(const DataFrame& df) const override;

    Array_ptr sample(int n,
                     const DataFrame& evidence_values,
                     unsigned int seed = std::random_device{}()) const override;

    py::dict conditional_parameters(const DataFrame& evidence_values) const;

    std::string ToString() const override;

    VectorXd cdf(const DataFrame& df) const;

    py::tuple __getstate__() const override;
    static CDPM __setstate__(py::tuple& t);
    static CDPM __setstate__(py::tuple&& t) { return __setstate__(t); }

private:
    void check_fitted() const {
        if (!fitted()) throw std::invalid_argument("CDPM factor not fitted.");
    }

    template <typename ArrowType>
    void _fit(const DataFrame& df);

    template <typename ArrowType>
    VectorXd _logl(const DataFrame& df) const;

    template <typename ArrowType>
    double _slogl(const DataFrame& df) const;

    template <typename ArrowType>
    Array_ptr _sample(int n, const DataFrame& evidence_values, unsigned int seed) const;

    template <typename ArrowType>
    py::dict _conditional_parameters(const DataFrame& evidence_values) const;

    template <typename ArrowType>
    VectorXd _cdf(const DataFrame& df) const;

    std::vector<std::string> m_variables;
    bool m_fitted;
    std::shared_ptr<dpm::InferenceMethod> m_inference_method;
    std::shared_ptr<arrow::DataType> m_training_type;
    size_t N;

    DPM m_joint;
    DPM m_marg;

    // Cached Conditional Parameters
    std::vector<MatrixXd> m_cond_transform; // A_k
    std::vector<VectorXd> m_cond_intercept; // b_k
    std::vector<MatrixXd> m_cond_cov;       // S_{cond}

    // Cached Marginal Parameters
    std::vector<MatrixXd> m_marg_prec;
    std::vector<double> m_marg_logdet;
};

}  // namespace factors::continuous

#endif  // PYBNESIAN_FACTORS_CONTINUOUS_CDPM_HPP
