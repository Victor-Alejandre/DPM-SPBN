#include <models/DPMSemiparametricBN.hpp>

namespace models {

std::shared_ptr<BayesianNetworkBase> DPMSemiparametricBNType::new_bn(const std::vector<std::string>& nodes) const {
    return std::make_shared<DPMSemiparametricBN>(nodes);
}

std::shared_ptr<ConditionalBayesianNetworkBase> DPMSemiparametricBNType::new_cbn(
    const std::vector<std::string>& nodes, const std::vector<std::string>& interface_nodes) const {
    return std::make_shared<ConditionalDPMSemiparametricBN>(nodes, interface_nodes);
}

}  // namespace models