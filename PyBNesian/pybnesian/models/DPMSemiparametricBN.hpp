#ifndef PYBNESIAN_MODELS_DPMSemiparametricBN_HPP
#define PYBNESIAN_MODELS_DPMSemiparametricBN_HPP

#include <models/BayesianNetwork.hpp>
#include <models/DynamicBayesianNetwork.hpp>
#include <factors/continuous/LinearGaussianCPD.hpp>
#include <factors/continuous/CDPM.hpp> 
#include <factors/discrete/DiscreteFactor.hpp>
#include <util/virtual_clone.hpp>

// Changed CKDEType to CDPMType
using factors::continuous::LinearGaussianCPDType, factors::continuous::CDPMType, factors::discrete::DiscreteFactorType;
using util::clone_inherit;
using util::FactorTypeVector;

namespace models {

class DPMSemiparametricBNType : public BayesianNetworkType {
public:
    DPMSemiparametricBNType(const DPMSemiparametricBNType&) = delete;
    void operator=(const DPMSemiparametricBNType&) = delete;

    static std::shared_ptr<DPMSemiparametricBNType> get() {
        static std::shared_ptr<DPMSemiparametricBNType> singleton =
            std::shared_ptr<DPMSemiparametricBNType>(new DPMSemiparametricBNType);
        return singleton;
    }

    static DPMSemiparametricBNType& get_ref() {
        static DPMSemiparametricBNType& ref = *DPMSemiparametricBNType::get();
        return ref;
    }

    std::shared_ptr<BayesianNetworkBase> new_bn(const std::vector<std::string>& nodes) const override;
    std::shared_ptr<ConditionalBayesianNetworkBase> new_cbn(
        const std::vector<std::string>& nodes, const std::vector<std::string>& interface_nodes) const override;

    bool is_homogeneous() const override { return false; }

    std::shared_ptr<FactorType> default_node_type() const override {
        throw std::runtime_error("default_node_type() for DPMSemiparametricBN is not defined.");
    }

    std::vector<std::shared_ptr<FactorType>> data_default_node_type(
        const std::shared_ptr<DataType>& dt) const override {
        switch (dt->id()) {
            case Type::DOUBLE:
            case Type::FLOAT:
                // Return CDPMType instead of CKDEType as the non-parametric alternative
                return {LinearGaussianCPDType::get(), CDPMType::get()};
            case Type::DICTIONARY:
                return {DiscreteFactorType::get()};
            default:
                throw std::invalid_argument("Data type [" + dt->ToString() +
                                            "] not compatible with DPMSemiparametricBNType");
        }
    }

    bool compatible_node_type(const BayesianNetworkBase& m,
                              const std::string& var,
                              const std::shared_ptr<FactorType>& nt) const override {
        // Check against CDPMType
        if (*nt != LinearGaussianCPDType::get_ref() && *nt != CDPMType::get_ref() &&
            *nt != DiscreteFactorType::get_ref())
            return false;

        if (*nt == DiscreteFactorType::get_ref()) {
            auto parents = m.parents(var);

            for (const auto& p : parents) {
                if (*m.node_type(p) != DiscreteFactorType::get_ref()) return false;
            }
        }

        return true;
    }

    bool compatible_node_type(const ConditionalBayesianNetworkBase& m,
                              const std::string& var,
                              const std::shared_ptr<FactorType>& nt) const override {
        // Check against CDPMType
        if (*nt != LinearGaussianCPDType::get_ref() && *nt != CDPMType::get_ref() &&
            *nt != DiscreteFactorType::get_ref())
            return false;

        if (*nt == DiscreteFactorType::get_ref()) {
            auto parents = m.parents(var);

            for (const auto& p : parents) {
                if (!m.is_interface(p) && *m.node_type(p) != DiscreteFactorType::get_ref()) return false;
            }
        }

        return true;
    }

    bool can_have_arc(const BayesianNetworkBase& m,
                      const std::string& source,
                      const std::string& target) const override {
        return *m.node_type(target) != DiscreteFactorType::get_ref() ||
               *m.node_type(source) == DiscreteFactorType::get_ref();
    }

    bool can_have_arc(const ConditionalBayesianNetworkBase& m,
                      const std::string& source,
                      const std::string& target) const override {
        return can_have_arc(static_cast<const BayesianNetworkBase&>(m), source, target);
    }

    std::vector<std::shared_ptr<FactorType>> alternative_node_type(const BayesianNetworkBase& model,
                                                                   const std::string& variable) const override {
        auto v = std::vector<std::shared_ptr<FactorType>>();

        if (*model.node_type(variable) == LinearGaussianCPDType::get_ref()) {
            v.reserve(1);
            // Suggest CDPM if currently Linear Gaussian
            v.push_back(CDPMType::get());
        } else if (*model.node_type(variable) == CDPMType::get_ref()) {
            v.reserve(1);
            // Suggest Linear Gaussian if currently CDPM
            v.push_back(LinearGaussianCPDType::get());
        }

        return v;
    }

    std::vector<std::shared_ptr<FactorType>> alternative_node_type(const ConditionalBayesianNetworkBase& model,
                                                                   const std::string& variable) const override {
        return alternative_node_type(static_cast<const BayesianNetworkBase&>(model), variable);
    }

    std::string ToString() const override { return "DPMSemiparametricNetworkType"; }

    py::tuple __getstate__() const override { return py::make_tuple(); }

    static std::shared_ptr<DPMSemiparametricBNType> __setstate__(py::tuple&) { return DPMSemiparametricBNType::get(); }

    static std::shared_ptr<DPMSemiparametricBNType> __setstate__(py::tuple&&) { return DPMSemiparametricBNType::get(); }

private:
    DPMSemiparametricBNType() { m_hash = reinterpret_cast<std::uintptr_t>(this); }
};

class DPMSemiparametricBN : public clone_inherit<DPMSemiparametricBN, BayesianNetwork> {
public:
    DPMSemiparametricBN(const std::vector<std::string>& nodes) : clone_inherit(DPMSemiparametricBNType::get(), nodes) {}

    DPMSemiparametricBN(const std::vector<std::string>& nodes, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, node_types) {}

    DPMSemiparametricBN(const ArcStringVector& arcs) : clone_inherit(DPMSemiparametricBNType::get(), arcs) {}

    DPMSemiparametricBN(const ArcStringVector& arcs, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), arcs, node_types) {}

    DPMSemiparametricBN(const std::vector<std::string>& nodes, const ArcStringVector& arcs)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, arcs) {}

    DPMSemiparametricBN(const std::vector<std::string>& nodes,
                     const ArcStringVector& arcs,
                     const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, arcs, node_types) {}

    DPMSemiparametricBN(const Dag& graph) : clone_inherit(DPMSemiparametricBNType::get(), graph) {}

    DPMSemiparametricBN(const Dag& graph, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), graph, node_types) {}

    DPMSemiparametricBN(Dag&& graph) : clone_inherit(DPMSemiparametricBNType::get(), std::move(graph)) {}

    DPMSemiparametricBN(Dag&& graph, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), std::move(graph), node_types) {}

    std::string ToString() const override { return "DPMSemiparametricBN"; }
};

class ConditionalDPMSemiparametricBN : public clone_inherit<ConditionalDPMSemiparametricBN, ConditionalBayesianNetwork> {
public:
    ConditionalDPMSemiparametricBN(const std::vector<std::string>& nodes, const std::vector<std::string>& interface_nodes)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, interface_nodes) {}

    ConditionalDPMSemiparametricBN(const std::vector<std::string>& nodes,
                                const std::vector<std::string>& interface_nodes,
                                const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, interface_nodes, node_types) {}

    ConditionalDPMSemiparametricBN(const std::vector<std::string>& nodes,
                                const std::vector<std::string>& interface_nodes,
                                const ArcStringVector& arcs)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, interface_nodes, arcs) {}

    ConditionalDPMSemiparametricBN(const std::vector<std::string>& nodes,
                                const std::vector<std::string>& interface_nodes,
                                const ArcStringVector& arcs,
                                const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), nodes, interface_nodes, arcs, node_types) {}

    ConditionalDPMSemiparametricBN(const ConditionalDag& graph) : clone_inherit(DPMSemiparametricBNType::get(), graph) {}

    ConditionalDPMSemiparametricBN(const ConditionalDag& graph, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), graph, node_types) {}

    ConditionalDPMSemiparametricBN(ConditionalDag&& graph)
        : clone_inherit(DPMSemiparametricBNType::get(), std::move(graph)) {}

    ConditionalDPMSemiparametricBN(ConditionalDag&& graph, const FactorTypeVector& node_types)
        : clone_inherit(DPMSemiparametricBNType::get(), std::move(graph), node_types) {}

    std::string ToString() const override { return "ConditionalDPMSemiparametricBN"; }
};

class DynamicDPMSemiparametricBN : public clone_inherit<DynamicDPMSemiparametricBN, DynamicBayesianNetwork> {
public:
    DynamicDPMSemiparametricBN(const std::vector<std::string>& variables, int markovian_order)
        : clone_inherit(DPMSemiparametricBNType::get(), variables, markovian_order) {}

    DynamicDPMSemiparametricBN(const std::vector<std::string>& variables,
                            int markovian_order,
                            std::shared_ptr<BayesianNetworkBase> static_bn,
                            std::shared_ptr<ConditionalBayesianNetworkBase> transition_bn)
        : clone_inherit(variables, markovian_order, static_bn, transition_bn) {
        if (static_bn->type_ref() != DPMSemiparametricBNType::get_ref())
            throw std::invalid_argument("Bayesian networks are not semiparametric.");
    }

    std::string ToString() const override { return "DynamicDPMSemiparametricBN"; }
};

}  // namespace models
#endif  // PYBNESIAN_MODELS_DPMSemiparametricBN_HPP