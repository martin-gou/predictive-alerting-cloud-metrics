#!/usr/bin/env bash
set -euo pipefail

DEST_ROOT="${1:-data/raw/exathlon_source}"

if [ -f "${DEST_ROOT}/data/raw/ground_truth.csv" ]; then
  echo "Exathlon data already extracted under ${DEST_ROOT}/data/raw"
  exit 0
fi

if [ -f "${DEST_ROOT}/data/raw/ground_truth.zip" ]; then
  echo "Exathlon zipped raw data already available under ${DEST_ROOT}/data/raw"
  exit 0
fi

if [ ! -d "${DEST_ROOT}/.git" ]; then
  mkdir -p "$(dirname "${DEST_ROOT}")"
  git clone --depth 1 https://github.com/exathlonbenchmark/exathlon "${DEST_ROOT}"
fi
echo "Exathlon raw data available at ${DEST_ROOT}/data/raw"
