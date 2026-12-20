#!/usr/bin/env bash
# Flash the eaw_mcu firmware (build.sh's) onto the Ventuno Q's STM32H5F5, from the
# Ventuno's Linux side: OpenOCD drives SWD over the GPIO lines (group gpiod, no
# sudo), and writes the core's loader and the sketch at 0x08100000.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CORE=$(ls -d ~/.arduino15/packages/arduino/hardware/zephyr/* | sort -V | tail -1)
BIN="$HERE/build/eaw_mcu.ino.bin-zsk.bin"
[ -f "$BIN" ] || { echo "no $BIN: run build.sh first" >&2; exit 1; }
/opt/openocd/bin/openocd -s /opt/openocd/share/openocd/scripts -f /opt/openocd/openocd_gpiod.cfg \
    -c "set filename0 $CORE/firmwares/zephyr-arduino_ventuno_q_stm32h5f5xx.elf" \
    -c "set filename1 $BIN" -c "set offset 0x08100000" \
    -f "$CORE/variants/arduino_ventuno_q_stm32h5f5xx/flash_sketch.cfg"
