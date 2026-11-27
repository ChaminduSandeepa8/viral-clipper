#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec /home/chamindu-sandeepa/miniconda3/envs/train_detection/bin/python -m src.app "$@"
