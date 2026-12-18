cmake_minimum_required(VERSION 3.16)
project(m3pro_manipulator_cpp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(M3PRO_ENABLE_COVERAGE "Enable gcov code coverage instrumentation" OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(arm_msgs REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(orocos_kdl REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(m3pro_core STATIC
  src/core/calibration.cpp
  src/core/config_loader.cpp
  src/core/kinematics.cpp
  src/core/collision_guard.cpp
  src/core/ik_solver.cpp
  src/core/grasp_planner.cpp
  src/core/compliant_gripper.cpp
  src/core/arm_state_estimator.cpp
  src/core/hsv_detector.cpp
  src/core/perception_3d.cpp
  src/core/pointcloud_detector.cpp
  src/core/pointcloud_cluster.cpp
  src/core/euclidean_3d_detector.cpp
  src/core/perception_factory.cpp
  src/core/jaw_verifier.cpp
  src/core/grasp_controller.cpp
  src/core/grasp_approach.cpp
  src/core/grasp_safety_guards.cpp
)
set_target_properties(m3pro_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(m3pro_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(m3pro_core
  PUBLIC Eigen3::Eigen
  PRIVATE kdl_parser::kdl_parser orocos-kdl yaml-cpp
)

add_library(m3pro_ros_nodes STATIC
  src/ros/arm_feedback_node.cpp
  src/ros/ros_command_sink.cpp
  src/ros/block_grasp_node.cpp
  src/ros/block_grasp_callbacks.cpp
  src/ros/block_grasp_scene.cpp
  src/ros/block_grasp_diagnostics.cpp
)
set_target_properties(m3pro_ros_nodes PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(m3pro_ros_nodes PUBLIC m3pro_core)
ament_target_dependencies(m3pro_ros_nodes PUBLIC
  rclcpp ament_index_cpp std_msgs sensor_msgs geometry_msgs diagnostic_msgs tf2_ros arm_msgs
)

if(M3PRO_ENABLE_COVERAGE)
  target_compile_options(m3pro_core PRIVATE --coverage -O0 -g)
  target_link_options(m3pro_core PUBLIC --coverage)
  target_compile_options(m3pro_ros_nodes PRIVATE --coverage -O0 -g)
  target_link_options(m3pro_ros_nodes PUBLIC --coverage)
else()
  target_precompile_headers(m3pro_core PRIVATE include/m3pro/core/pch.hpp)
endif()

add_executable(arm_feedback_node src/ros/arm_feedback_main.cpp)
target_link_libraries(arm_feedback_node m3pro_ros_nodes)

add_executable(block_grasp_node src/ros/block_grasp_main.cpp)
target_link_libraries(block_grasp_node m3pro_ros_nodes)

install(TARGETS m3pro_core m3pro_ros_nodes
  EXPORT export_m3pro_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(TARGETS arm_feedback_node block_grasp_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS
  scripts/m3pro_ctl.py
  scripts/m3pro_power_monitor.py
  scripts/m3pro_metrics_collectors.py
  scripts/m3pro_metrics_logger.py
  scripts/m3pro_detector_adapters.py
  scripts/m3pro_detector_2d_node.py
  scripts/m3pro_yoloworld_node.py
  scripts/m3pro_cloud_relay.py
  scripts/m3pro_mcu_bridge.py
  scripts/m3pro_robot_bringup.py
  scripts/m3pro_size_scheduler.py
  scripts/m3pro_size_orchestrator.py
  scripts/m3pro_voice_planner.py
  scripts/m3pro_voice_grasp_node.py
  scripts/m3pro_ssh_transport.py
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_export_targets(export_m3pro_core HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(M3PRO_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/config")

  macro(m3pro_add_gtest target src_file)
    ament_add_gtest(${target} ${src_file})
    target_link_libraries(${target} m3pro_core)
    target_compile_definitions(${target} PRIVATE M3PRO_TEST_CONFIG_DIR="${M3PRO_CONFIG_DIR}")
  endmacro()

  m3pro_add_gtest(test_core_types_and_smart_ptrs test/test_core_types_and_smart_ptrs.cpp)
  m3pro_add_gtest(test_calibration_and_kinematics test/test_calibration_and_kinematics.cpp)
  target_link_libraries(test_calibration_and_kinematics kdl_parser::kdl_parser orocos-kdl)
  m3pro_add_gtest(test_collision_guard test/test_collision_guard.cpp)
  m3pro_add_gtest(test_perception_3d test/test_perception_3d.cpp)
  m3pro_add_gtest(test_pointcloud_detector test/test_pointcloud_detector.cpp)
  m3pro_add_gtest(test_arm_state_estimator test/test_arm_state_estimator.cpp)
  m3pro_add_gtest(test_compliant_gripper test/test_compliant_gripper.cpp)
  m3pro_add_gtest(test_grasp_controller test/test_grasp_controller.cpp)
  m3pro_add_gtest(test_zero_alloc_hotpath test/test_zero_alloc_hotpath.cpp)
  m3pro_add_gtest(test_blue_cylinder_mvp test/test_blue_cylinder_mvp.cpp)
  target_link_libraries(test_blue_cylinder_mvp kdl_parser::kdl_parser orocos-kdl)

  ament_add_gtest(test_ros_nodes test/test_ros_nodes.cpp)
  target_link_libraries(test_ros_nodes m3pro_ros_nodes)
  target_compile_definitions(test_ros_nodes PRIVATE M3PRO_TEST_CONFIG_DIR="${M3PRO_CONFIG_DIR}")

  ament_add_gtest(test_fault_injection_matrix test/test_fault_injection_matrix.cpp)
  target_link_libraries(test_fault_injection_matrix m3pro_ros_nodes)
  target_compile_definitions(test_fault_injection_matrix PRIVATE M3PRO_TEST_CONFIG_DIR="${M3PRO_CONFIG_DIR}")

  ament_add_gtest(test_human_and_lift_safety test/test_human_and_lift_safety.cpp)
  target_link_libraries(test_human_and_lift_safety m3pro_ros_nodes)
  target_compile_definitions(test_human_and_lift_safety PRIVATE M3PRO_TEST_CONFIG_DIR="${M3PRO_CONFIG_DIR}")

  ament_add_gtest(test_size_orchestration_cpp test/test_size_orchestration_cpp.cpp)
  target_link_libraries(test_size_orchestration_cpp m3pro_ros_nodes)
  target_compile_definitions(test_size_orchestration_cpp PRIVATE M3PRO_TEST_CONFIG_DIR="${M3PRO_CONFIG_DIR}")

  add_test(
    NAME test_m3pro_ctl
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_m3pro_ctl.py"
  )
  add_test(
    NAME test_yoloworld_and_launch
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_yoloworld_and_launch.py"
  )
  add_test(
    NAME test_metrics_logger
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_metrics_logger.py"
  )
  add_test(
    NAME test_size_orchestrator
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_size_orchestrator.py"
  )
  add_test(
    NAME test_voice_grasp
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_voice_grasp.py"
  )
endif()

ament_package()
