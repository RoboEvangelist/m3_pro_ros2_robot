#ifndef M3PRO_CORE_CONFIG_LOADER_HPP_
#define M3PRO_CORE_CONFIG_LOADER_HPP_

#include <string>

#include "m3pro/core/calibration.hpp"

namespace m3pro::core {

/**
 *  Startup YAML/URDF loader and validator for arm calibration, hand-eye extrinsics,
 *  safety envelopes, and detector thresholds. Reads files and allocates only during init;
 *  never called on real-time control or perception hot paths.
 *  @param  urdf_path         Path to M3Pro.urdf robot description file.
 *  @param  offset_yaml_path  Path to offset_value.yaml containing base Cartesian bias.
 *  @param  config_yaml_path  Path to manipulator_config.yaml parameter file.
 *  @return Validated CalibrationConfig on success, or FileNotFound/ParseError/ValidationFailed.
 */
Result<CalibrationConfig> load_and_validate_calibration(
    const std::string& urdf_path,
    const std::string& offset_yaml_path,
    const std::string& config_yaml_path);

}  // namespace m3pro::core

#endif  // M3PRO_CORE_CONFIG_LOADER_HPP_
