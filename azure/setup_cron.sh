#!/usr/bin/env bash
set -euo pipefail

# Setup script for 1GB RAM Ubuntu Azure VM (24/7 Peak-Time Scheduler)
APP_DIR="${1:-$HOME/viral-clipper}"
QUEUE_DIR="${2:-$HOME/queue}"

mkdir -p "$QUEUE_DIR" "$APP_DIR/logs"

if [ ! -d "$APP_DIR/venv" ]; then
  python3 -m venv "$APP_DIR/venv"
fi

"$APP_DIR/venv/bin/pip" install --upgrade pip
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/azure/requirements.txt"

# US/UK Peak Times in UTC:
# 15:00 UTC = 8:30 PM SL (10:00 AM EST / 3:00 PM UK)
# 18:00 UTC = 11:30 PM SL (1:00 PM EST / 6:00 PM UK)
# 22:30 UTC = 4:00 AM SL  (5:30 PM EST / 10:30 PM UK)
CRON_TAG="# viral-clipper-peak-upload"
CRON_JOBS=$(cat <<EOF
0 15 * * * $APP_DIR/venv/bin/python $APP_DIR/azure/uploader.py --queue-dir $QUEUE_DIR >> $APP_DIR/logs/upload.log 2>&1 $CRON_TAG
0 18 * * * $APP_DIR/venv/bin/python $APP_DIR/azure/uploader.py --queue-dir $QUEUE_DIR >> $APP_DIR/logs/upload.log 2>&1 $CRON_TAG
30 22 * * * $APP_DIR/venv/bin/python $APP_DIR/azure/uploader.py --queue-dir $QUEUE_DIR >> $APP_DIR/logs/upload.log 2>&1 $CRON_TAG
EOF
)

(crontab -l 2>/dev/null | grep -v "$CRON_TAG" || true; echo "$CRON_JOBS") | crontab -

echo "Azure 24/7 peak-time cron jobs installed!"
crontab -l | grep "$CRON_TAG"

