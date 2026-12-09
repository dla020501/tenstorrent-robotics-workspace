#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
exec 9>/tmp/ttrl-locks/chip21.lock
flock -w 120 9
python owners.py
for row in 'octo fixed' 'groot fixed' 'octo roll 0 1 2'; do
 read -r -a args <<< "$row"
 ext="${args[0]}-${args[1]}"
 export FP32_RUN="$D/${args[0]}"
 timeout 1200 taskset -c 48-53 ./run.sh 21 "$ext" residual_gain.py "${args[@]}" >"logs/$ext.log" 2>&1
done
