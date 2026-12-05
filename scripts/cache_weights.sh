#!/usr/bin/env bash
# Download the ImageNet ResNet50 weights once into a persistent folder (default /phfs/weights).
# run_remote.sh then copies them from there instead of downloading in every job.
#
# Usage: bash cache_weights.sh [target_dir]
set -euo pipefail

DIR="${1:-/phfs/weights}"
FILE="resnet50-11ad3fa6.pth"  # torchvision ResNet50_Weights.IMAGENET1K_V2
URL="https://download.pytorch.org/models/$FILE"
SHA256_PREFIX="11ad3fa6"      # torchvision checks that the sha256 starts with this

mkdir -p "$DIR"
if [ -f "$DIR/$FILE" ]; then
    echo "already exists: $DIR/$FILE"
else
    curl -L --fail -o "$DIR/$FILE.part" "$URL"
    mv "$DIR/$FILE.part" "$DIR/$FILE"
fi

SUM="$(sha256sum "$DIR/$FILE" | cut -c1-8)"
if [ "$SUM" = "$SHA256_PREFIX" ]; then
    echo "OK  $DIR/$FILE  ($(du -h "$DIR/$FILE" | cut -f1), sha256 $SUM...)"
else
    echo "hash mismatch ($SUM != $SHA256_PREFIX), deleting the file; run again" >&2
    rm -f "$DIR/$FILE"
    exit 1
fi
