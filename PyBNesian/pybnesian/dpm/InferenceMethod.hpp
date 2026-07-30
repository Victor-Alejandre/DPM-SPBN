#ifndef PYBNESIAN_DPM_INFERENCEMETHOD_HPP
#define PYBNESIAN_DPM_INFERENCEMETHOD_HPP

#include <dataset/dataset.hpp>
#include <Eigen/Dense>
#include <vector>
#include <memory>
#include <pybind11/pybind11.h>

namespace dpm {

using dataset::DataFrame;

class InferenceMethod {
public:
    virtual ~InferenceMethod() {}

    // ADD THIS LINE:
    virtual std::shared_ptr<InferenceMethod> clone() const = 0;

    // Main method: Calculates parameters and stores them in the protected members below
    virtual void infer(const DataFrame& df, const std::vector<std::string>& variables) = 0;

    // Getters: Return CPU objects (Eigen)
    const std::vector<Eigen::VectorXd>& means() const { return m_means; }
    const std::vector<Eigen::MatrixXd>& covariances() const { return m_covariances; }
    const Eigen::VectorXd& mixture_weights() const { return m_mixture_weights; }
    const std::vector<double>& degrees_of_freedom() const { return m_degrees_of_freedom; }

    virtual bool is_python_derived() const { return false; }
    virtual std::string ToString() const = 0;
    virtual pybind11::tuple __getstate__() const = 0;

    // [FIX] Restored these methods required by pybindings_dpm.cpp
    static std::shared_ptr<InferenceMethod>& keep_python_alive(std::shared_ptr<InferenceMethod>& b) {
        if (b && b->is_python_derived()) {
            auto o = pybind11::cast(b);
            auto keep_python_state_alive = std::make_shared<pybind11::object>(o);
            auto ptr = o.cast<InferenceMethod*>();
            b = std::shared_ptr<InferenceMethod>(keep_python_state_alive, ptr);
        }
        return b;
    }

    static std::shared_ptr<InferenceMethod> keep_python_alive(const std::shared_ptr<InferenceMethod>& b) {
        if (b && b->is_python_derived()) {
            auto o = pybind11::cast(b);
            auto keep_python_state_alive = std::make_shared<pybind11::object>(o);
            auto ptr = o.cast<InferenceMethod*>();
            return std::shared_ptr<InferenceMethod>(keep_python_state_alive, ptr);
        }
        return b;
    }

protected:
    // CPU Storage for results. 
    // DPM will read these and upload them to OpenCL buffers.
    std::vector<Eigen::VectorXd> m_means;
    std::vector<Eigen::MatrixXd> m_covariances;
    Eigen::VectorXd m_mixture_weights;
    std::vector<double> m_degrees_of_freedom;
};

}  // namespace dpm

#endif  // PYBNESIAN_DPM_INFERENCEMETHOD_HPP