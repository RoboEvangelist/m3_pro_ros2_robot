from setuptools import find_packages, setup

package_name = "grasp_overlay"

setup(
    name=package_name,
    version="0.1.0",
    # Ship the framework-agnostic core + adapters + thin ROS node.
    # Tests are excluded from the installed package.
    packages=find_packages(exclude=["tests", "tests.*"]),
    data_files=[
        # ament resource index marker
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        # package manifest
        ("share/" + package_name, ["package.xml"]),
        # launch files
        ("share/" + package_name + "/launch", ["launch/grasp_lan.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@yahboom.local",
    description=(
        "Additive, LAN-only prompt-driven grasp overlay for the ROSMASTER M3 Pro: "
        "natural language -> open-vocabulary bbox -> existing Yahboom grasp pipeline."
    ),
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # Thin rclpy node: /grasp_prompt + camera -> /corner_xy (+ JoyState).
            "open_vocab_bbox_node = grasp_overlay.ros.open_vocab_bbox_node:main",
            # Thin bridge: /pos_xyz (Position) -> PosInfo (AprilTagInfo) for direct grasp.
            "pos_to_posinfo_bridge = grasp_overlay.ros.pos_to_posinfo_bridge:main",
            # Base-fixed grasp: /corner_xy + depth --(tf2)--> base -> IK -> arm6_joints.
            "fixed_camera_grasp_executor = grasp_overlay.ros.fixed_camera_grasp_executor:main",
        ],
    },
)
