#!/bin/bash
set -u
cd "$(dirname "$0")"
TT_LOGGER_TYPES=Op TT_LOGGER_LEVEL=Trace TT_METAL_LOGGER_TYPES=Op TT_METAL_LOGGER_LEVEL=Trace timeout 120 ./run.sh pointwise.py equivalent > logs/equivalent.log 2>&1
timeout 180 ./run.sh pointwise.py vector > logs/vector.log 2>&1
timeout 120 ./run.sh probe.py 0 db > logs/00_db.log 2>&1
