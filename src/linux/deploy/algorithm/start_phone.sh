#!/usr/bin/env bash
set -eu
base=$(dirname "$(readlink -f "$0")")
preview=$(mktemp -d /dev/shm/lightpose-preview-XXXXXX)
cp "$base/web/index.html" "$preview/"
python3 -m http.server 18765 --bind 127.0.0.1 --directory "$preview" >/dev/null 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    rm -f "$preview"/{index.html,frame.jpg,frame.tmp.jpg}
    rmdir "$preview"
}
trap cleanup EXIT
sleep .25
kill -0 "$server"
bash "$base/capture_pose.sh" --live --portrait cw --min-score 0.55 --preview-jpeg "$preview/frame.jpg"
