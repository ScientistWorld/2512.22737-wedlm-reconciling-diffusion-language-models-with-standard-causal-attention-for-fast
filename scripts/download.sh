#!/bin/bash
# Estimated download size: ~15.3 GB (WeDLM-7B-Instruct weights, bf16 safetensors).
# Disk usage after download: ~15.3 GB.
#
# The GSM8K questions used by the gym are committed: the visible train slice in
# data/gsm8k_train_slice.jsonl and the hidden split in eval/test/ (built once by
# eval/test/build_split.py from the public GSM8K files). Nothing else is fetched,
# so no GSM8K answer file sits next to the model at test time.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/WeDLM-7B-Instruct/model-00004-of-00004.safetensors ]; then
  huggingface-cli download tencent/WeDLM-7B-Instruct \
    --local-dir data/downloads/WeDLM-7B-Instruct \
    --local-dir-use-symlinks False
fi
