"""ROS 2 adapters: thin nodes that wire topics to the framework-agnostic core.

These are the ONLY modules that import rclpy. They contain no algorithm logic —
they convert ROS messages to/from core types and delegate to the injected
coordinator/pipeline. Importing this package does not require rclpy until a node
is actually constructed.
"""
