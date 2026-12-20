#!/usr/bin/env bash
# T4 replay self-check: launch, wait for /hoop/estimate, sample hz, echo once.
set +u

source /opt/ros/jazzy/setup.bash

INSTALL_SETUP="${HOOP_INSTALL_SETUP:-}"
if [ -z "$INSTALL_SETUP" ]; then
  for c in /mnt/f/bigtask/ros2_ws/install/setup.bash \
           "$HOME/hoop_ws/install/setup.bash"; do
    if [ -f "$c" ]; then INSTALL_SETUP="$c"; break; fi
  done
fi
if [ -z "$INSTALL_SETUP" ] || [ ! -f "$INSTALL_SETUP" ]; then
  echo "ERROR: install/setup.bash not found" >&2
  exit 1
fi
echo "sourcing $INSTALL_SETUP"
source "$INSTALL_SETUP"

OUT="${T4_CHECK_OUT:-/tmp/t4_check}"
mkdir -p "$OUT"
rm -f "$OUT"/*

ros2 launch hoop_localizer replay.launch.py > "$OUT/launch.log" 2>&1 &
LPID=$!

cleanup() {
  kill -INT "$LPID" 2>/dev/null || true
  sleep 2
  kill "$LPID" 2>/dev/null || true
  pkill -f "ros2 bag play .*recording.mcap" 2>/dev/null || true
  pkill -f "hoop_localizer/lib/hoop_localizer/localizer" 2>/dev/null || true
}
trap cleanup EXIT

FIRST=0
for i in $(seq 1 20); do
  if timeout 1.5 ros2 topic echo /hoop/estimate --once \
        > "$OUT/echo.txt" 2>/dev/null; then
    if [ -s "$OUT/echo.txt" ]; then FIRST=1; break; fi
  fi
  sleep 0.5
done
if [ "$FIRST" -ne 1 ]; then
  echo "WARNING: no /hoop/estimate within ~40 s"
fi

# Sample both topics concurrently so both windows fall inside bag playback.
timeout 5.5 ros2 topic hz /camera/color/image/compressed \
  > "$OUT/hz_img.txt" 2>&1 &
HZ_IMG=$!
timeout 5.5 ros2 topic hz /hoop/estimate \
  > "$OUT/hz_est.txt" 2>&1 &
HZ_EST=$!
wait "$HZ_IMG" "$HZ_EST" || true

# Let the bag finish before killing, so the received-frame count can be
# compared with the bag's 194 images.
for i in $(seq 1 40); do
  if ! pgrep -f "ros2 bag play .*recording.mcap" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

cleanup
trap - EXIT

echo "=== image hz ==="
grep -E "average rate" "$OUT/hz_img.txt" | tail -3 || true
echo "=== estimate hz ==="
grep -E "average rate" "$OUT/hz_est.txt" | tail -3 || true
echo "=== echo sample (head 20) ==="
head -20 "$OUT/echo.txt" 2>/dev/null || true
echo "=== camera_info ==="
grep -m1 "CameraInfo" "$OUT/launch.log" || true
echo "=== total frames ==="
grep -m1 "TOTAL_FRAMES_RECEIVED" "$OUT/launch.log" || true
echo "=== launch tail ==="
tail -20 "$OUT/launch.log"
