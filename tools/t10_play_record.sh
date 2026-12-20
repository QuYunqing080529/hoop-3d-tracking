#!/usr/bin/env bash
# T10 one-shot: record the two outputs while replaying the source bag.
set +u
source /opt/ros/jazzy/setup.bash 2>/dev/null || true

BAG="${1:?source bag}"
RATE="${2:-0.1}"
OUT="${3:?output bag dir}"

rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
echo "T10_RECORD_START out=$OUT rate=$RATE"
ros2 bag record -s mcap -o "$OUT" /hoop/estimate /hoop/observation \
  > /tmp/t10_record.log 2>&1 &
REC=$!
sleep 8
python3 /mnt/f/bigtask/tools/t10_replay.py --bag "$BAG" --timeout 120
sleep 20
kill -INT "$REC" 2>/dev/null || true
wait "$REC" 2>/dev/null || true
echo "T10_RECORD_DONE"
