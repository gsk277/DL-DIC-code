#!/usr/bin/env bash
set -euo pipefail

STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="autodl_results_${STAMP}.tar.gz"

tar -czf "$ARCHIVE" "实验结果/AutoDL"
echo "Packed: $ARCHIVE"

