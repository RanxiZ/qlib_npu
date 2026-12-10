#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_ASC_ARCHITECTURES=dav-3510 "$@"
cmake --build build -j
