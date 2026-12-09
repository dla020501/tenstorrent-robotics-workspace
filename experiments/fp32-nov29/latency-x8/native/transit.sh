#!/bin/bash
set -eu
cd "$(dirname "$0")"
for entry in '8 5 a' '1 15 a' '1 15 b' '8 5 b'; do
 read -r width number mark <<< "$entry"
 name="copy-x$width-$mark"
 ./run.sh "$number" "$number" "$width" transfer.py "$name.json" > "$name.log" 2>&1
done
