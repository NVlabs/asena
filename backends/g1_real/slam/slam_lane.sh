#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail

SYS=${SYSNAV_ROOT:-${ASENA_HOME:-/home/unitree/asena}/SysNav}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ss -ulpn 2>/dev/null | grep -q ':56301 '; then
    echo "[slam-lane] REFUSING: UDP 56301 already bound (stream_server" \
         "--lidar still owns the Mid-360). Stop the lidar unit first:" \
         "stack_ctl.py stop lidar (theta is unaffected — it is a separate unit)."
    exit 1
fi

source /opt/ros/jazzy/setup.bash
source "$SYS/install/setup.bash"

cleanup() {
    kill 0 2>/dev/null
    pkill -TERM -f "arize_slam.launch.py" 2>/dev/null
    pkill -TERM -f "arise_slam_mid360/lib" 2>/dev/null
}
trap cleanup EXIT INT TERM HUP

echo "[slam-lane] driver (Mid-360 @ 192.168.123.120 -> /lidar/scan)"
cp -f "$HERE/MID360_config_g1.json" \
    "$SYS/install/livox_ros_driver2/share/livox_ros_driver2/config/MID360_config.json"
ros2 launch livox_ros_driver2 msg_MID360_launch.py \
    user_config_path:="$HERE/MID360_config_g1.json" &
sleep 3

mkdir -p "$HOME/.asena/logs"
echo "[slam-lane] bridge (ROS -> ZMQ :5561 lidar + slam_pose) + supervised arise_slam"
python3 "$HERE/ros_zmq_bridge.py" --pub-port 5561 \
    --slam-launch "ros2 launch arise_slam_mid360 arize_slam.launch.py" \
    --slam-log "$HOME/.asena/logs/arise_slam.log" &

wait
