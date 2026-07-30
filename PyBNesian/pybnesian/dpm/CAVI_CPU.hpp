#ifndef PYBNESIAN_DPM_CAVI_HPP
#define PYBNESIAN_DPM_CAVI_HPP

#include <dataset/dataset.hpp>
#include <dpm/InferenceMethod.hpp>
#include <Eigen/Dense>
#include <vector>
#include <optional>
#include <memory>
#include <string>

namespace arrow {
class DataType;
}
using dataset::DataFrame;

namespace dpm {

using MatrixRowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct GaussianParameters {
    Eigen::VectorXd nk;
    Eigen::MatrixXd means;
    std::vector<Eigen::MatrixXd> covariances;
};

struct KMeans {
    int n_clusters;
    int max_iter;
    int random_state;

    KMeans(int n_clusters, int max_iter, int random_state); 
    Eigen::VectorXi fit(const MatrixRowMajor& X);
};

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
    );

    ~CAVI() override = default;
    
    void init_param(int random_state, const DataFrame& df);
    void infer(const DataFrame& df, const std::vector<std::string>& variables) override;

    std::string ToString() const override { return "CAVI"; }
    pybind11::tuple __getstate__() const override { return pybind11::make_tuple(); }
    static std::shared_ptr<CAVI> __setstate__(pybind11::tuple&) { return std::make_shared<CAVI>(); }

    std::shared_ptr<InferenceMethod> clone() const override {
        return std::make_shared<CAVI>(
            m_n_components, m_tol, m_reg_covar, m_max_iter, m_n_init,
            m_weight_concentration_prior_user, m_mean_precision_prior_user,
            m_mean_prior_user, m_degrees_of_freedom_prior_user,
            m_covariance_prior_user, m_random_state, m_training_type
        );
    }

private:
    void _infer(const DataFrame& df);
    void _init_param(int random_state, const MatrixRowMajor& X);

    void _estimate_gaussian_parameters(const MatrixRowMajor& X, const MatrixRowMajor& resp, double reg_covar);
    void _estimate_weights();
    void _estimate_means();
    void _estimate_precisions();

    void _estimate_log_prob(const MatrixRowMajor& X);
    Eigen::VectorXd _estimate_log_weights();
    double _compute_lower_bound(const MatrixRowMajor& log_resp, const Eigen::VectorXd& log_prob_norm);

    // --- Configuration ---
    int m_n_components;
    double m_tol;
    double m_reg_covar;
    int m_max_iter;
    int m_n_init;
    
    // Priors
    double m_weight_concentration_prior_;
    double m_mean_precision_prior_;
    Eigen::VectorXd m_mean_prior_;
    double m_degrees_of_freedom_prior_;
    Eigen::MatrixXd m_covariance_prior_;

    std::optional<double> m_weight_concentration_prior_user;
    std::optional<double> m_mean_precision_prior_user;
    std::optional<Eigen::VectorXd> m_mean_prior_user;
    std::optional<double> m_degrees_of_freedom_prior_user;
    std::optional<Eigen::MatrixXd> m_covariance_prior_user;

    int m_random_state;
    std::shared_ptr<arrow::DataType> m_training_type;
    std::vector<std::string> m_variables;

    // --- Internal Variational Parameters (Stick-Breaking DP) ---
    Eigen::VectorXd m_weight_concentration_1; 
    Eigen::VectorXd m_weight_concentration_2; 
    Eigen::VectorXd m_mean_precision;       
    Eigen::MatrixXd m_means_param;          
    Eigen::VectorXd m_degrees_of_freedom_param; // Internal use
    
    std::vector<Eigen::MatrixXd> m_covariances_param;   
    std::vector<Eigen::MatrixXd> m_precisions_cholesky; 

    // --- Workspace Buffers ---
    GaussianParameters m_gp_buffer; 
    MatrixRowMajor m_resp_buffer;
    MatrixRowMajor m_log_resp_buffer;
    MatrixRowMajor m_log_prob_buffer;
    MatrixRowMajor m_weighted_log_prob_buffer;
    Eigen::VectorXd m_log_prob_norm_buffer;
    Eigen::VectorXd m_sqrt_resp_buffer; 

    // --- Best Parameters Cache ---
    double m_best_lower_bound;
    Eigen::VectorXd m_best_weight_concentration_1;
    Eigen::VectorXd m_best_weight_concentration_2;
    Eigen::VectorXd m_best_mean_precision;
    Eigen::MatrixXd m_best_means_param;
    Eigen::VectorXd m_best_degrees_of_freedom;
    std::vector<Eigen::MatrixXd> m_best_covariances_param;
    std::vector<Eigen::MatrixXd> m_best_precisions_cholesky;

    MatrixRowMajor m_X_cached;
    bool m_data_cached = false;

};

}  // namespace dpm

#endif  // PYBNESIAN_DPM_CAVI_HPP