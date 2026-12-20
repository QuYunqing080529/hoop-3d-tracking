"""One-command online E1G+OPT3 replay: subscribes to bag color/depth topics."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    segment = LaunchConfiguration("segment")
    bag = LaunchConfiguration("bag")
    rate = LaunchConfiguration("rate")
    start_delay = LaunchConfiguration("start_delay")
    color_topic = LaunchConfiguration("color_topic")
    depth_topic = LaunchConfiguration("depth_topic")
    frame_id = LaunchConfiguration("frame_id")
    output_json = LaunchConfiguration("output_json")
    default_bag = ("/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
                   "Stream_20261204_234019_315/recording.mcap")
    online_node = Node(
        package="hoop_localizer",
        executable="online_localizer",
        name="hoop_localizer_online",
        output="screen",
        parameters=[{
            "segment": segment,
            "bag": bag,
            "expected_frames": 0,
            "color_topic": color_topic,
            "depth_topic": depth_topic,
            "frame_id": frame_id,
            "output_json": output_json,
            "auto_exit": True,
        }],
    )
    qos_path = os.path.join(get_package_share_directory("hoop_localizer"), "config", "bag_qos_overrides.yaml")
    bag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", bag, "--rate", rate, "--qos-profile-overrides-path", qos_path],
        output="screen",
    )
    return LaunchDescription([
        DeclareLaunchArgument("segment", default_value="A",
                              description="Dataset segment: A|B|C|S (sets reference seed/keyframe/global data)"),
        DeclareLaunchArgument("bag", default_value=default_bag,
                              description="Path to the MCAP bag to play (color+depth topics)"),
        DeclareLaunchArgument("rate", default_value="0.12",
                              description="ros2 bag play rate (fraction of real time; lowered so the online pipeline keeps up)"),
        DeclareLaunchArgument("start_delay", default_value="6.0",
                              description="Seconds to wait for the online node to load reference data before bag play"),
        DeclareLaunchArgument("color_topic", default_value="/camera/color/image/compressed"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_rect"),
        DeclareLaunchArgument("frame_id", default_value="base_link"),
        DeclareLaunchArgument("output_json", default_value="",
                              description="Optional path to record published online states JSON (for verification)"),
        online_node,
        TimerAction(period=start_delay,
                    actions=[bag_play]),
        RegisterEventHandler(OnProcessExit(
            target_action=online_node,
            on_exit=[EmitEvent(event=Shutdown(reason="online hoop_localizer finished"))])),
    ])
