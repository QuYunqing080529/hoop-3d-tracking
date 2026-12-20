"""One-command E1G+OPT3 frozen-result replay for A/B/C/S."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    segment = LaunchConfiguration("segment")
    publish_hz = LaunchConfiguration("publish_hz")
    auto_exit = LaunchConfiguration("auto_exit")
    frame_id = LaunchConfiguration("frame_id")
    topic_state = LaunchConfiguration("topic_state")
    topic_obs = LaunchConfiguration("topic_obs")
    return LaunchDescription([
        DeclareLaunchArgument(
            "segment", default_value="A",
            description="Dataset segment: A (occlusion), B (strong reflection), "
                        "C (strong reflection + slight shake), S (20261213 no-difficulty)"),
        DeclareLaunchArgument("publish_hz", default_value="30.0",
                              description="Replay publishing rate (Hz)"),
        DeclareLaunchArgument("auto_exit", default_value="true",
                              description="Exit after publishing all frames"),
        DeclareLaunchArgument("frame_id", default_value="base_link"),
        DeclareLaunchArgument("topic_state", default_value="/hoop/estimate"),
        DeclareLaunchArgument("topic_obs", default_value="/hoop/observation"),
        Node(
            package="hoop_localizer",
            executable="localizer",
            name="hoop_localizer",
            output="screen",
            parameters=[{
                "segment": segment,
                "publish_hz": ParameterValue(publish_hz, value_type=float),
                "auto_exit": ParameterValue(auto_exit, value_type=bool),
                "frame_id": frame_id,
                "topic_state": topic_state,
                "topic_obs": topic_obs,
                "topic_debug": "/hoop/debug_point",
            }],
        ),
    ])
