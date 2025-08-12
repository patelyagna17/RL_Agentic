#!/usr/bin/env bash
set -e
here="$(cd "$(dirname "$0")" && pwd)"
python3 "$here/code/eval.py" --ckpt "$here/models/controller_9feat_v1.pt" --episodes "${1:-50}"
