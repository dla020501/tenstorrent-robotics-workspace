#!/bin/bash
set -eu
cd "$(dirname "$0")"
python wheel_fetch.py
sfpi_tar=./new_wheel/sfpi-7.93.0.txz
if [[ ! -f "$sfpi_tar" ]]; then
 curl --fail -L --retry 2 -o "$sfpi_tar" https://github.com/tenstorrent/sfpi/releases/download/7.93.0/sfpi_7.93.0_x86_64_debian.txz
fi
printf '%s %s\n' f1801f6475f6430b5a188e3e8f2da76da6a442e736e0ce2a0211e5e940926878 "$sfpi_tar" | sha256sum -c -
if [[ ! -x new_wheel/site/ttnn/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ ]]; then
 tar -xf "$sfpi_tar" -C new_wheel/site/ttnn/runtime
fi
./run.sh bundle >bundle.log 2>&1
./run.sh wheel >wheel.log 2>&1
./latest_extra.sh probe.py latest >latest.log 2>&1
./attention_port.sh >attention-port.log 2>&1
./latest_extra.sh gelu_probe.py >gelu.log 2>&1
./latest_extra.sh attention_latest.py 32 >attention-latest-32.log 2>&1
./latest_extra.sh attention_latest.py 64 >attention-latest-64.log 2>&1
./latest_extra.sh embedding_padding.py >embedding-padding.log 2>&1
python upstream.py
python aggregate.py
