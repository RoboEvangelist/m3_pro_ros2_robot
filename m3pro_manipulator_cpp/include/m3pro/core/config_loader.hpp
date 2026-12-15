#ifndef M3PRO_CORE_CONFIG_LOADER_HPP_
#define M3PRO_CORE_CONFIG_LOADER_HPP_

#include <string>

#include "m3pro/core/calibration.hpp"

namespace m3pro::core {

// Startup loader (reads files and parses YAML; never called on hotpath).
Result<CalibrationConfig> load_and_validate_calibration(
    const std::string& urdf_path,
    const std::string& offset_yaml_path,
    const std::string& config_yaml_path);

}  // namespace m3pro::core

#endif  // M3PRO_CORE_CONFIG_LOADER_HPP_
