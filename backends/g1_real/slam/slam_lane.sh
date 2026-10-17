#!/bin/bash
# SLAM lane: livox_ros_driver2 + arise_slam_mid360 +
# the ROS->ZMQ bridge, as ONE foreground group.
#
# Topology: the vendored Livox ROS driver OWNS the Mid-360 while this lane
# runs (it is the only producer of the per-point timestamps/line/tag the
# LOAM front-end needs). stream_server's --lidar unit must be DOWN first —
# this script refuses to start if anything else holds the point port, so
# the failure is loud instead of two processes silently splitting packets.
# Every ZMQ consumer (deck BEV, facade terrain map, guard) keeps working:
# the bridge re-publishes byte-compatible FLU frames on the same wire, plus
# "slam_pose" / "slam_keypose" from arise_slam.
#
#   bash slam_lane.sh            # foreground; Ctrl-C stops all three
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

# HUP included: tmux kill-session sends SIGHUP, and an untrapped HUP left
# the Livox driver alive holding the SDK's :56000 discovery socket — every
# relaunch then failed its bind (observed on first bring-up).
# ... and the bridge's supervised arise_slam runs in its OWN session (so the
# bridge can kill exactly that tree), which `kill 0` does not reach: sweep it
# by name too, or every lane restart stacks another SLAM into the same map
# (four instances, a spinning map).
cleanup() {
    kill 0 2>/dev/null
    pkill -TERM -f "arize_slam.launch.py" 2>/dev/null
    pkill -TERM -f "arise_slam_mid360/lib" 2>/dev/null
}
trap cleanup EXIT INT TERM HUP

echo "[slam-lane] driver (Mid-360 @ 192.168.123.120 -> /lidar/scan)"
# The launch file IGNORES user_config_path and reads the config installed in
# the workspace share dir (observed: driver bound upstream's 192.168.1.5 —
# EADDRNOTAVAIL — with our path on the command line). Stamp our network
# config over the installed one at every start, so rebuilds can't revert it.
cp -f "$HERE/MID360_config_g1.json" \
    "$SYS/install/livox_ros_driver2/share/livox_ros_driver2/config/MID360_config.json"
ros2 launch livox_ros_driver2 msg_MID360_launch.py \
    user_config_path:="$HERE/MID360_config_g1.json" &
sleep 3

# arise_slam is launched BY THE BRIDGE: its feature_extraction_node
# dies with SIGABRT minutes after launch while `ros2 launch` keeps the other
# nodes alive, so the lane looked up with no scan or pose on the wire (a whole
# recorded session ran that way; RESET MAP was the only cure). The bridge sees the message ages and relaunches it; the launch
# output goes to a persistent log (/tmp is wiped by a reboot).
mkdir -p "$HOME/.asena/logs"
echo "[slam-lane] bridge (ROS -> ZMQ :5561 lidar + slam_pose) + supervised arise_slam"
python3 "$HERE/ros_zmq_bridge.py" --pub-port 5561 \
    --slam-launch "ros2 launch arise_slam_mid360 arize_slam.launch.py" \
    --slam-log "$HOME/.asena/logs/arise_slam.log" &

wait
