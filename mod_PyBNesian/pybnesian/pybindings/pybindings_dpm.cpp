#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>
#include <pybind11/operators.h>
#include <dpm/DPM.hpp>
#include <dpm/InferenceMethod.hpp>
#include <dpm/CAVI_CPU.hpp>
#include <dpm/CAVI_ALPHA.hpp>
#include <dpm/MemoizedCAVI.hpp>
#include <dpm/MemoizedAlphaCAVI.hpp>
#include <util/exceptions.hpp>

namespace py = pybind11;

using dpm::DPM, dpm::InferenceMethod, dpm::CAVI;
using dataset::DataFrame;

// =================================================================================================
// Trampoline for InferenceMethod
// =================================================================================================
class PyInferenceMethod : public InferenceMethod {
public:
    using InferenceMethod::InferenceMethod;

    void infer(const DataFrame& df, const std::vector<std::string>& variables) override {
        PYBIND11_OVERRIDE_PURE(void, InferenceMethod, infer, df, variables);
    }

    std::shared_ptr<InferenceMethod> clone() const override {
        PYBIND11_OVERRIDE_PURE(std::shared_ptr<InferenceMethod>, InferenceMethod, clone, );
    }

    std::string ToString() const override {
        PYBIND11_OVERRIDE_PURE_NAME(std::string, InferenceMethod, "__str__", ToString, );
    }

    py::tuple __getstate__() const override {
        py::gil_scoped_acquire gil;
        py::function override = py::get_override(static_cast<const InferenceMethod*>(this), "__getstate_extra__");
        if (override) {
            return py::make_tuple(true, override());
        } else {
            return py::make_tuple(false, py::make_tuple());
        }
    }

    static void __setstate__(py::object& self, py::tuple& t) {
        py::gil_scoped_acquire gil;
        auto pyType = py::type::of<InferenceMethod>();
        pyType.attr("__init__")(self);

        auto ptr = self.cast<const InferenceMethod*>();

        auto extra_info = t[0].cast<bool>();
        if (extra_info) {
            py::function override = py::get_override(ptr, "__setstate_extra__");
            if (override) {
                override(t[1]);
            } else {
                py::pybind11_fail("Tried to call function \"InferenceMethod::__setstate_extra__\"");
            }
        }
    }
};

// =================================================================================================
// Module Definition
// =================================================================================================
void pybindings_dpm(py::module& root) {
    // ---------------------------------------------------------------------------------------------
    // InferenceMethod Binding
    // ---------------------------------------------------------------------------------------------
    py::class_<InferenceMethod, PyInferenceMethod, std::shared_ptr<InferenceMethod>>(
        root, "InferenceMethod", R"doc(
An :class:`InferenceMethod <pybnesian.InferenceMethod>` defines the strategy used to estimate the parameters 
(means, covariances, weights) of a Dirichlet Process Mixture model (DPM).

This is an abstract base class. To implement a custom inference method in Python, you must inherit from this class
and implement the ``infer`` method.
)doc")
        .def(py::init<>(), R"doc(
Initializes an :class:`InferenceMethod <pybnesian.InferenceMethod>`.
)doc")
        .def("infer",
             &InferenceMethod::infer,
             py::arg("df"),
             py::arg("variables"),
             R"doc(
Runs the inference algorithm on the given data to learn the mixture components.

:param df: DataFrame containing the training data.
:param variables: A list of variable names to model.
)doc")
        // Expose properties to allow Python implementations to update the state
        .def_property("means", 
            [](const InferenceMethod& self) { return self.means(); },
            [](InferenceMethod& self, const std::vector<Eigen::VectorXd>& m) { 
                throw std::runtime_error("Setting means directly from Python is not currently supported for the base class.");
            },
            R"doc(
Gets the mean vectors of the mixture components found by the inference method.
)doc")
        .def_property_readonly("covariances", &InferenceMethod::covariances, R"doc(
Gets the covariance matrices of the mixture components found by the inference method.
)doc")
        .def_property_readonly("mixture_weights", &InferenceMethod::mixture_weights, R"doc(
Gets the mixture weights found by the inference method.
)doc")
        .def("__getstate__", [](const InferenceMethod& self) { return self.__getstate__(); })
        .def("__setstate__", [](py::object& self, py::tuple& t) { PyInferenceMethod::__setstate__(self, t); })
        .def("__repr__", [](const InferenceMethod& self) { return self.ToString(); })
        .def("__str__", [](const InferenceMethod& self) { return self.ToString(); });

    // ---------------------------------------------------------------------------------------------
    // DPM Binding
    // ---------------------------------------------------------------------------------------------
    py::class_<DPM>(root, "DPM", R"doc(
This class implements a Dirichlet Process Mixture (DPM) model for a set of variables.

The DPM models the joint probability density function as an infinite mixture of Gaussian components, 
fitting the number of components automatically based on the data complexity.

.. math::

    f(\mathbf{x}) = \sum_{k=1}^{\infty} \pi_k \mathcal{N}(\mathbf{x} | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)

where :math:`\pi_k` are the mixture weights, and :math:`\mathcal{N}` is the multivariate Gaussian distribution.
)doc")
        .def(py::init<std::vector<std::string>>(), py::arg("variables"), R"doc(
Initializes a DPM with the given ``variables``. It uses :class:`CAVI <pybnesian.CAVI>` 
as the default inference method.

:param variables: List of variable names.
)doc")
        .def(py::init<>([](std::vector<std::string> variables, std::shared_ptr<InferenceMethod> inference_method) {
                 return DPM(variables, InferenceMethod::keep_python_alive(inference_method));
             }),
             py::arg("variables"),
             py::arg("inference_method"),
             R"doc(
Initializes a DPM with the given ``variables`` and a specific ``inference_method``.

:param variables: List of variable names.
:param inference_method: The strategy used to fit the model parameters (e.g., CAVI).
)doc")
        .def("variables", &DPM::variables, R"doc(
Gets the variable names included in the model.

:returns: List of variable names.
)doc")
        .def("num_instances", &DPM::num_instances, R"doc(
Gets the number of training instances (:math:`N`) used to fit the model.

:returns: Number of training instances.
)doc")
        .def("num_variables", &DPM::num_variables, R"doc(
Gets the number of variables (dimensionality) of the model.

:returns: Number of variables.
)doc")
        .def("num_components", &DPM::num_components, R"doc(
Gets the number of active Gaussian components found by the inference method.

:returns: Number of components.
)doc")
        .def("fitted", &DPM::fitted, R"doc(
Checks whether the model has been fitted.

:returns: True if the model is fitted, False otherwise.
)doc")
        .def("data_type", &DPM::data_type, R"doc(
Returns the :class:`pyarrow.DataType` that represents the physical data type (float or double) used by the DPM.

:returns: The :class:`pyarrow.DataType` of the internal buffers.
)doc")
        // Model Parameters
        .def("mixture_weights", &DPM::mixture_weights, R"doc(
Returns the weights of the mixture components.

:returns: A :class:`numpy.ndarray` vector containing the mixing coefficients :math:`\pi_k`.
)doc")
        .def("means", &DPM::means, R"doc(
Returns the mean vectors of the mixture components.

:returns: A list of :class:`numpy.ndarray` vectors, where the i-th vector is the mean :math:`\boldsymbol{\mu}_i`.
)doc")
        .def("covariances", &DPM::covariances, R"doc(
Returns the covariance matrices of the mixture components.

:returns: A list of :class:`numpy.ndarray` matrices, where the i-th matrix is the covariance :math:`\boldsymbol{\Sigma}_i`.
)doc")
        .def("degrees_of_freedom", &DPM::degrees_of_freedom, R"doc(
Returns the degrees of freedom for the components.

:returns: A list of floats.
)doc")
        // Core Methods
        .def("fit", (void(DPM::*)(const DataFrame&)) &DPM::fit, py::arg("df"), R"doc(
Fits the :class:`DPM <pybnesian.DPM>` model using the data in ``df``. 

This triggers the inference method (e.g., CAVI) to estimate the number of components, means, covariances, and weights.

:param df: DataFrame used for training.
)doc")
        .def("logl", &DPM::logl, py::return_value_policy::take_ownership, py::arg("df"), R"doc(
Returns the log-likelihood of each instance in the DataFrame ``df``.

:param df: DataFrame to compute the log-likelihood for.
:returns: A :class:`numpy.ndarray` vector where the i-th value is the log-likelihood of the i-th instance.
)doc")
        .def("slogl", &DPM::slogl, py::arg("df"), R"doc(
Returns the sum of the log-likelihood of each instance in the DataFrame ``df``.

:param df: DataFrame to compute the sum of log-likelihoods.
:returns: The total log-likelihood (float).
)doc")
        .def("save", &DPM::save, py::arg("filename"), R"doc(
Saves the :class:`DPM <pybnesian.DPM>` object to a pickle file.

:param filename: The path to the output file.
)doc")
        // Pickling Support
        .def(py::pickle([](const DPM& self) { return self.__getstate__(); },
                        [](py::tuple t) { return DPM::__setstate__(t); }));

    // =============================================================================================
    // LAMBDA-WRAPPED INFERENCE METHODS (Bypasses PyArrow Type Errors)
    // =============================================================================================

    // ---------------------------------------------------------------------------------------------
    // Standard CAVI Binding
    // ---------------------------------------------------------------------------------------------
    py::class_<CAVI, InferenceMethod, std::shared_ptr<CAVI>>(root, "CAVI", R"doc(
Implements Coordinate Ascent Variational Inference (CAVI) for Dirichlet Process Mixtures.
)doc")
        .def(py::init([](int n_components, double tol, double reg_covar, int max_iter, int n_init,
                         std::optional<double> weight_concentration_prior, std::optional<double> mean_precision_prior,
                         std::optional<Eigen::VectorXd> mean_prior, std::optional<double> degrees_of_freedom_prior,
                         std::optional<Eigen::MatrixXd> covariance_prior, int random_state) {
            return std::make_shared<CAVI>(
                n_components, tol, reg_covar, max_iter, n_init,
                weight_concentration_prior, mean_precision_prior,
                mean_prior, degrees_of_freedom_prior, covariance_prior,
                random_state, nullptr // <--- Takes exactly 1 extra argument (training_type)
            );
        }),
             py::arg("n_components") = 10,
             py::arg("tol") = 0.001,
             py::arg("reg_covar") = 1e-6,
             py::arg("max_iter") = 1000,
             py::arg("n_init") = 1,
             py::arg("weight_concentration_prior") = std::nullopt,
             py::arg("mean_precision_prior") = std::nullopt,
             py::arg("mean_prior") = std::nullopt,
             py::arg("degrees_of_freedom_prior") = std::nullopt,
             py::arg("covariance_prior") = std::nullopt,
             py::arg("random_state") = 0)
        .def("init_param", &CAVI::init_param, py::arg("random_state"), py::arg("df"))
        .def(py::pickle([](const CAVI& self) { return self.__getstate__(); },
                        [](py::tuple t) { return CAVI::__setstate__(t); }));

    // ---------------------------------------------------------------------------------------------
    // GPCAVI Binding
    // ---------------------------------------------------------------------------------------------
    py::class_<dpm::GPCAVI, InferenceMethod, std::shared_ptr<dpm::GPCAVI>>(root, "GPCAVI", R"doc(
Dirichlet Process Coordinate Ascent Variational Inference (GPCAVI) method with a Gamma prior on the scaling parameter.
)doc")
        .def(py::init([](int n_components, double tol, double reg_covar, int max_iter, int n_init, 
                         std::optional<double> s1_prior, std::optional<double> s2_prior, 
                         std::optional<double> mean_precision_prior, std::optional<Eigen::VectorXd> mean_prior, 
                         std::optional<double> degrees_of_freedom_prior, std::optional<Eigen::MatrixXd> covariance_prior, 
                         int random_state) {
            return std::make_shared<dpm::GPCAVI>(
                n_components, tol, reg_covar, max_iter, n_init,
                s1_prior, s2_prior, mean_precision_prior, mean_prior,
                degrees_of_freedom_prior, covariance_prior, random_state
                // <--- NO nullptr here! GPCAVI expects exactly 12 arguments.
            );
        }),
             py::arg("n_components") = 10,
             py::arg("tol") = 0.001,
             py::arg("reg_covar") = 1e-6,
             py::arg("max_iter") = 100,
             py::arg("n_init") = 1,
             py::arg("s1_prior") = std::nullopt,
             py::arg("s2_prior") = std::nullopt,
             py::arg("mean_precision_prior") = std::nullopt,
             py::arg("mean_prior") = std::nullopt,
             py::arg("degrees_of_freedom_prior") = std::nullopt,
             py::arg("covariance_prior") = std::nullopt,
             py::arg("random_state") = 0)
        .def(py::pickle([](const dpm::GPCAVI& self) { return self.__getstate__(); },
                        [](py::tuple& t) { return dpm::GPCAVI::__setstate__(t); }));

    // ---------------------------------------------------------------------------------------------
    // MemoizedCAVI Binding (Dirichlet)
    // ---------------------------------------------------------------------------------------------
    py::class_<dpm::MemoizedCAVI, InferenceMethod, std::shared_ptr<dpm::MemoizedCAVI>>(root, "MemoizedCAVI", R"doc(
Memoized Variational Inference for DPMM (Dirichlet Prior).
)doc")
        .def(py::init([](int n_components, int batch_size, double tol, double reg_covar, int max_iter, int n_init, 
                         int birth_freq, int birth_max_iter, 
                         std::optional<double> weight_concentration_prior, std::optional<double> mean_precision_prior, 
                         std::optional<Eigen::VectorXd> mean_prior, std::optional<double> degrees_of_freedom_prior, 
                         std::optional<Eigen::MatrixXd> covariance_prior, int random_state) {
            return std::make_shared<dpm::MemoizedCAVI>(
                n_components, batch_size, tol, reg_covar, max_iter, n_init,
                birth_freq, birth_max_iter, // <--- Passes the 2 birth variables
                weight_concentration_prior, mean_precision_prior, mean_prior,
                degrees_of_freedom_prior, covariance_prior, random_state,
                nullptr, std::vector<std::string>() // <--- training_type and variables
            );
        }),
             py::arg("n_components") = 10,
             py::arg("batch_size") = 0,
             py::arg("tol") = 1e-4,
             py::arg("reg_covar") = 1e-6,
             py::arg("max_iter") = 100,
             py::arg("n_init") = 1,
             py::arg("birth_freq") = 1,
             py::arg("birth_max_iter") = 15,
             py::arg("weight_concentration_prior") = std::nullopt,
             py::arg("mean_precision_prior") = std::nullopt,
             py::arg("mean_prior") = std::nullopt,
             py::arg("degrees_of_freedom_prior") = std::nullopt,
             py::arg("covariance_prior") = std::nullopt,
             py::arg("random_state") = 0)
        .def(py::pickle([](const dpm::MemoizedCAVI& self) { return self.__getstate__(); },
                        [](py::tuple t) { return dpm::MemoizedCAVI::__setstate__(t); }));

    // ---------------------------------------------------------------------------------------------
    // MemoizedGPCAVI Binding (Alpha/Gamma stick-breaking)
    // ---------------------------------------------------------------------------------------------
    py::class_<dpm::MemoizedGPCAVI, InferenceMethod, std::shared_ptr<dpm::MemoizedGPCAVI>>(root, "MemoizedGPCAVI", R"doc(
Memoized Variational Inference for DPMM with Gamma prior on Alpha.
)doc")
        .def(py::init([](int n_components, int batch_size, double tol, double reg_covar, int max_iter, int n_init, 
                         int birth_freq, int birth_max_iter, // <--- EXPOSED TO PYTHON HERE
                         std::optional<double> s1_prior, std::optional<double> s2_prior, 
                         std::optional<double> mean_precision_prior, std::optional<Eigen::VectorXd> mean_prior, 
                         std::optional<double> degrees_of_freedom_prior, std::optional<Eigen::MatrixXd> covariance_prior, 
                         int random_state) {
            return std::make_shared<dpm::MemoizedGPCAVI>(
                n_components, batch_size, tol, reg_covar, max_iter, n_init,
                birth_freq, birth_max_iter, // <--- NOW PROPERLY PASSED TO C++
                s1_prior, s2_prior, mean_precision_prior, mean_prior,
                degrees_of_freedom_prior, covariance_prior, random_state,
                nullptr, std::vector<std::string>() // <--- training_type and variables
            );
        }),
             py::arg("n_components") = 10,
             py::arg("batch_size") = 0,
             py::arg("tol") = 1e-4,
             py::arg("reg_covar") = 1e-6,
             py::arg("max_iter") = 100,
             py::arg("n_init") = 1,
             py::arg("birth_freq") = 1,          // <--- DEFAULT ARGS
             py::arg("birth_max_iter") = 15,     // <--- DEFAULT ARGS
             py::arg("s1_prior") = std::nullopt,
             py::arg("s2_prior") = std::nullopt,
             py::arg("mean_precision_prior") = std::nullopt,
             py::arg("mean_prior") = std::nullopt,
             py::arg("degrees_of_freedom_prior") = std::nullopt,
             py::arg("covariance_prior") = std::nullopt,
             py::arg("random_state") = 0)
        .def(py::pickle([](const dpm::MemoizedGPCAVI& self) { return self.__getstate__(); },
                        [](py::tuple t) { return dpm::MemoizedGPCAVI::__setstate__(t); }));                        

}