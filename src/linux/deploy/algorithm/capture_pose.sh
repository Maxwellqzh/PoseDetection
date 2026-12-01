#!/usr/bin/env bash
set -eo pipefail
base=$(dirname "$(readlink -f "$0")")
if [[ ${1:-} == --help ]]; then
    echo 'Usage: ./capture_pose.sh [--frames N | --live] [--display] [--portrait cw|ccw | --bbox X Y W H]'
    exit
fi
exec 9>"/tmp/lightpose-camera.lock"
flock -n 9 || { echo 'Another capture is running.' >&2; exit 1; }
source /etc/profile.d/xrt_setup.sh
source /etc/profile.d/pynq_venv.sh
if [[ " $* " == *" --live "* && " $* " == *" --portrait "* && -z ${DISPLAY:-} ]]; then
    export DISPLAY=:0
    XAUTHORITY=$(ps -C Xorg -o args= | awk '{for(i=1;i<NF;i++) if($i=="-auth") print $(i+1)}')
    export XAUTHORITY
fi
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /tmp/lightpose-session-XXXXXX)
trap 'rm -f "$work/loaded.xclbin"; rmdir "$work" 2>/dev/null || true' EXIT
cd "$work"
if [[ " $* " == *" --live "* ]]; then
    python3 -u "$base/capture_pose.py" "$@"
else
    mkdir -p "$base/results"
    out="$base/results/pose_$(date +%Y%m%d_%H%M%S)_$$"
    python3 -u "$base/capture_pose.py" "$@" --output "$out"
    echo "Output: $out"
fi
