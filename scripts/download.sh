#!/bin/bash
# Estimated download size: ~16 GB for WeDLM weights plus ~5 MB for GSM8K.
# Disk usage after unpacking: ~16 GB.
# Downloads the released WeDLM-7B-Instruct weights and public GSM8K files.
# The Hugging Face model config URL and GSM8K raw GitHub URL were verified
# with 2xx responses before this script was written.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/WeDLM-7B-Instruct/config.json ]; then
  huggingface-cli download tencent/WeDLM-7B-Instruct \
    --local-dir data/downloads/WeDLM-7B-Instruct \
    --local-dir-use-symlinks False
fi

mkdir -p data/downloads/gsm8k
if [ ! -e data/downloads/gsm8k/test.jsonl ]; then
  curl --fail --show-error -L \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
    -o data/downloads/gsm8k/test.jsonl
fi
if [ ! -e data/downloads/gsm8k/train.jsonl ]; then
  curl --fail --show-error -L \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl \
    -o data/downloads/gsm8k/train.jsonl
fi
