#ifndef PYBNESIAN_DPM_MEMOIZED_CAVI_HPP
#define PYBNESIAN_DPM_MEMOIZED_CAVI_HPP

#include <dataset/dataset.hpp>
#include <dpm/InferenceMethod.hpp>
#include <dpm/CAVI_CPU.hpp> // Reuse KMeans and GaussianParameters
#include <Eigen/Dense>
#include <vector>
#include <optional>
#include <memory>
#include <random>
#include <string>

namespace arrow {
class DataType;
}
using dataset::DataFrame;

namespace dpm {

using MatrixRowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class MemoizedCAVI : public InferenceMethod {
public:
    MemoizedCAVI(
        int n_components = 5,
        int batch_size = 0, // 0 means auto-compute with safety limits
        double tol = 1e-3,
        double reg_covar = 1e-6,
        int max_iter = 1000,
        int n_init = 1,
        int birth_freq = 1,          // 1 = every iter, 0 = disabled
        int birth_max_iter = 15,     // Mini-VI learning steps
        std::optional<double> weight_concentration_prior = std::nullopt,
        std::optional<double> mean_precision_prior = std::nullopt,
        std::optional<Eigen::VectorXd> mean_prior = std::nullopt,
        std::optional<double> degrees_of_freedom_prior = std::nullopt,
        std::optional<Eigen::MatrixXd> covariance_prior = std::nullopt,
        int random_state = 0,
        std::shared_ptr<arrow::DataType> training_type = nullptr,
        std::vector<std::string> variables = std::vector<std::string>()
    );

    std::shared_ptr<InferenceMethod> clone() const override {
        return std::make_shared<MemoizedCAVI>(*this);
    }

    void infer(const DataFrame& df, const std::vector<std::string>& variables) override;
    
    std::string ToString() const override { return "MemoizedCAVI"; }
    static MemoizedCAVI __setstate__(pybind11::tuple t);
    bool is_python_derived() const override { return false; }
    pybind11::tuple __getstate__() const override;

private:
    void _initialize_parameters(const MatrixRowMajor& X);
    void _update_global_parameters();
    void _update_precisions_cholesky();

    // Portable, cross-platform random primitives
    // (std::shuffle and std::discrete_distribution are implementation-defined
    //  and produce different sequences on GCC/libstdc++ vs MSVC)
    void _portable_shuffle(std::vector<int>& v);
    int  _portable_discrete(const double* weights, int n);

    // Dynamic Moves
    void _propose_birth();
    void _greedy_merge();

    // Exact ELBO tracking
    double _compute_elbo_from_stats(const Eigen::VectorXd& N_k, const Eigen::MatrixXd& X_k, 
                                    const std::vector<Eigen::MatrixXd>& XX_k, double sum_r_log_r, int K);

    // Hyperparameters
    int m_n_components;
    int m_batch_size;
    double m_tol;
    double m_reg_covar;
    int m_max_iter;
    int m_n_init;
    int m_birth_freq;
    int m_birth_max_iter;
    
    // Priors
    double m_weight_concentration_prior;
    double m_mean_precision_prior;
    Eigen::VectorXd m_mean_prior;
    double m_degrees_of_freedom_prior;
    Eigen::MatrixXd m_covariance_prior;
    
    std::optional<double> m_weight_concentration_prior_user;
    std::optional<double> m_mean_precision_prior_user;
    std::optional<Eigen::VectorXd> m_mean_prior_user;
    std::optional<double> m_degrees_of_freedom_prior_user;
    std::optional<Eigen::MatrixXd> m_covariance_prior_user;

    // m_random_state stores the user-visible seed (used to re-seed m_rng at the
    // start of each infer() call and serialised in __getstate__).
    // m_rng is the single shared generator that advances monotonically throughout
    // a run; all random decisions draw from it in a fixed, deterministic order.
    int m_random_state;
    mutable std::mt19937 m_rng;

    std::shared_ptr<arrow::DataType> m_training_type;
    std::vector<std::string> m_variables;

    // --- Sufficient Statistics Buffers (Memoized Architecture) ---
    int m_B; 
    size_t m_N_total;
    MatrixRowMajor m_X_cached;

    Eigen::MatrixXd m_batch_N; 
    std::vector<Eigen::MatrixXd> m_batch_X; 
    std::vector<std::vector<Eigen::MatrixXd>> m_batch_XX; 

    // Precomputed Entropies for fast exact merges
    std::vector<Eigen::MatrixXd> m_batch_entropy_pairs; 
    Eigen::MatrixXd m_global_entropy_pairs;
    double m_global_entropy; 

    // Global Accumulators
    Eigen::VectorXd m_global_N; 
    Eigen::MatrixXd m_global_X; 
    std::vector<Eigen::MatrixXd> m_global_XX; 

    // --- Internal Variational Parameters ---
    Eigen::VectorXd m_weight_concentration_1; 
    Eigen::VectorXd m_weight_concentration_2; 
    Eigen::VectorXd m_mean_precision;       
    Eigen::MatrixXd m_means_param;          
    Eigen::VectorXd m_degrees_of_freedom_param; 
    std::vector<Eigen::MatrixXd> m_covariances_param;   
    std::vector<Eigen::MatrixXd> m_precisions_cholesky; 
    
    // --- Birth Move Adoption State ---
    bool m_has_active_birth = false;
    int m_birth_old_K = 0;
    Eigen::VectorXd m_S_prime_N;
    Eigen::MatrixXd m_S_prime_X;
    std::vector<Eigen::MatrixXd> m_S_prime_XX;
};

}  // namespace dpm

#endif  // PYBNESIAN_DPM_MEMOIZED_CAVI_HPP

