#include "m3pro/core/perception_interfaces.hpp"

#include <utility>

#include "m3pro/core/euclidean_3d_detector.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/perception_3d.hpp"
#include "m3pro/core/pointcloud_detector.hpp"

namespace m3pro::core {

Result<std::unique_ptr<IBlockDetector2D>> PerceptionFactory::create_detector_2d(
    const std::string_view backend) {
  if (backend == "hsv") {
    return Result<std::unique_ptr<IBlockDetector2D>>::success(
        std::make_unique<ZeroAllocHsvDetector>());
  }
  return Result<std::unique_ptr<IBlockDetector2D>>::error(
      StatusCode::kInvalidArgument, "Unknown 2D C++ detector backend");
}

Result<std::unique_ptr<IPointCloudDetector3D>> PerceptionFactory::create_pointcloud_detector_3d(
    const std::string_view backend,
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<ITracer> tracer,
    std::shared_ptr<PipelineMetrics> metrics) {
  if (kinematics == nullptr || !kinematics->initialized()) {
    return Result<std::unique_ptr<IPointCloudDetector3D>>::error(
        StatusCode::kNotInitialized, "Kinematics must be initialized before creating 3D detector");
  }
  std::unique_ptr<PointCloudClusterDetector3D> det;
  if (backend == "grid_euclidean") {
    det = std::make_unique<PointCloudClusterDetector3D>();
  } else if (backend == "euclidean_3d") {
    det = std::make_unique<Euclidean3DClusterDetector>();
  } else {
    return Result<std::unique_ptr<IPointCloudDetector3D>>::error(
        StatusCode::kInvalidArgument, "Unknown 3D pointcloud detector backend");
  }
  const Status valid = det->validate_config(kinematics->calibration());
  if (!valid.ok) {
    return Result<std::unique_ptr<IPointCloudDetector3D>>::error(valid.code, valid.detail.view());
  }
  det->init(std::move(kinematics), std::move(tracer), std::move(metrics));
  return Result<std::unique_ptr<IPointCloudDetector3D>>::success(std::move(det));
}

Result<std::unique_ptr<IDepthPoseEstimator3D>> PerceptionFactory::create_depth_estimator_3d(
    const std::string_view backend,
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<ITracer> tracer,
    std::shared_ptr<PipelineMetrics> metrics) {
  if (kinematics == nullptr || !kinematics->initialized()) {
    return Result<std::unique_ptr<IDepthPoseEstimator3D>>::error(
        StatusCode::kNotInitialized, "Kinematics must be initialized before creating depth estimator");
  }
  if (backend == "pca_depth") {
    auto est = std::make_unique<DepthPoseEstimator3D>();
    est->init(std::move(kinematics), std::move(tracer), std::move(metrics));
    return Result<std::unique_ptr<IDepthPoseEstimator3D>>::success(std::move(est));
  }
  return Result<std::unique_ptr<IDepthPoseEstimator3D>>::error(
      StatusCode::kInvalidArgument, "Unknown 3D depth pose estimator backend");
}

}  // namespace m3pro::core
