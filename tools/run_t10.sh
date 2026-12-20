#!/usr/bin/env bash
set +u
source /opt/ros/jazzy/setup.bash
source /mnt/f/bigtask/ros2_ws/install/setup.bash
exec ros2 launch hoop_localizer replay.launch.py "$@"
