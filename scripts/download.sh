#!/bin/bash
# Estimated download size: ~16 GB. Disk usage after unpacking: ~16 GB.
# Downloads the released WeDLM-7B-Instruct weights used by the curated
# reproduction benchmark. The Hugging Face config URL was verified with
# a 2xx response before this script was written.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/WeDLM-7B-Instruct/config.json ]; then
  huggingface-cli download tencent/WeDLM-7B-Instruct \
    --local-dir data/downloads/WeDLM-7B-Instruct \
    --local-dir-use-symlinks False
fi
