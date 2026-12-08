#!/usr/bin/env bash
# install-toolchain.sh <url> <dest>: downloads a self-built DPC++ archive
# (*.tar.zst, toolchain under a single top-level directory) and unpacks it into
# <dest>. Needs curl, tar and zstd.
set -euo pipefail

url=$1 dest=$2
command -v zstd >/dev/null || { echo "install-toolchain.sh needs zstd" >&2; exit 1; }
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT

echo "==> Downloading DPC++ from $url"
curl -fL --retry 3 -o "$archive" "$url"
mkdir -p "$dest"
tar -I zstd -xf "$archive" -C "$dest" --strip-components=1
