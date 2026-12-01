#!/usr/bin/env bash
set -eo pipefail
base=$(dirname "$(readlink -f "$0")")
source /etc/profile.d/xrt_setup.sh
source /etc/profile.d/pynq_venv.sh
exec 9>/tmp/lightpose-camera.lock
flock -n 9 || { echo 'Another capture is running.' >&2; exit 1; }
if [[ -z ${DISPLAY:-} ]] && pgrep -x Xorg >/dev/null; then
    export DISPLAY=:0
    XAUTHORITY=$(ps -C Xorg -o args= | awk '{for(i=1;i<NF;i++) if($i=="-auth") print $(i+1)}')
    export XAUTHORITY
fi
export PYTHONDONTWRITEBYTECODE=1
exec python3 -u "$base/backend.py" "$@"
