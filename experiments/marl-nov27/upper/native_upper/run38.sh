#!/bin/bash
set -eu
where=$(cd "$(dirname "$0")" && pwd)
source "${MAPUSH_NATIVE_ENV:-$where/../../mapush/native_runtime.sh}"
ulimit -c 0
exec python -u "$where/$1" "${@:2}"
