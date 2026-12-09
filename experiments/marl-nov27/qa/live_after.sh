#!/usr/bin/env bash
set -eu
cd /data/s2/minseok/marl-nov27/qa
stty -echo
python -u check_live.py after-live.json data/mapush-adam27.zip data/mapush-fixed-adam.zip data/mapush-resident-source.zip data/upper27_code.zip data/mapush-box-separation.png files/marl-mapush-adam27-mid-resident_ppo.py-e01de77f.html files/marl-mapush-adam27-upper-resident_ppo.py-35bf365a.html media/mapush-adam27-seed2026_cpu_resident_xla_primitive_1.mp4 media/mapush-adam27-seed2026_tt_resident_xla_primitive_1.mp4
