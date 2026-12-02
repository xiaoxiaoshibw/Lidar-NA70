"""Launch file for the unified NA70 causal thin-wire tracker ROS2 node."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    default_params = PathJoinSubstitution([
        FindPackageShare("na70_wire_tracker"),
        "config",
        "wire_tracker.yaml",
    ])
    params_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Path to ROS2 parameters YAML for na70_wire_tracker.",
    )
    mode_arg = DeclareLaunchArgument(
        "mode",
        default_value="playground",
        description="Runtime mode: 'playground' (default) or 'airborne' (200 m+ open-air avoidance).",
    )
    node = Node(
        package="na70_wire_tracker",
        executable="wire_tracker_node",
        name="na70_wire_tracker",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"mode": LaunchConfiguration("mode")},
        ],
    )
    return LaunchDescription([params_arg, mode_arg, node])
