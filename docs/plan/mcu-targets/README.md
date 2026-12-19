---
status: draft
issue: branes-ai/embodied-ai-workloads#79
---
# Plan: MCU targets

## Goal

Put low-end microcontrollers on the results pages, next to the CPUs and GPUs. The point is to show how far they are from the performance autonomy needs. An MCU result is useful even when it misses a loop rate by orders of magnitude, because it marks the bottom of the range. The summary figures' 100/50/25/10% budgets then show the gap directly.

The MCUs chosen are the ones flight hardware actually uses (FPV flight controllers, autopilots, ESCs) and robotics in general. Flight controllers rarely come as devkits, so each MCU here is benchmarked on a devkit of the same chip or family.

## The integration problem, and the setup

A flight controller has no network port and no debug probe. Each devkit below has its own USB debug probe, and some also have Ethernet or Wi-Fi. They join the networked setup through one Linux host in the lab, the MCU host:

- **Connection:** the devkits plug into a powered USB hub on the MCU host. This can be any of the lab's Linux machines, or a Raspberry Pi kept for the purpose.
- **Flashing:** probe-rs or OpenOCD flashes every Arm board through its on-board probe (ST-LINK, CMSIS-DAP, AT-Link). The ESP32-S3 uses Espressif's esptool.
- **Results:** each board sends its runs back over the probe's virtual serial port. The MCU host writes ordinary `BenchmarkResult` files under the board's machine id, as every other machine does.
- **Firmware:** Zephyr supports every MCU in the list, so the benchmark firmware is written once and built per board.
- **Power:**
  - On the Nucleo boards, the IDD jumper isolates the MCU's supply. An INA226 in its place measures the MCU alone, without the probe. The MCU host reads several INA226s on one I2C bus.
  - The other boards are measured with an inline USB power meter, which includes the probe and the regulators. The results record that as board power.

## The targets

The first target is the Arduino Ventuno Q's on-board STM32H5F5: a Cortex-M33 at 250 MHz with a single-precision FPU, 4 MB of flash and 1.5 MB of RAM. It runs Arduino's core on Zephyr, and Linux reaches it through `arduino-router`. The ten below come after it.

| # | MCU | Core, clock, FPU | Where it is common | Devkit | Integration |
|---|---|---|---|---|---|
| 1 | STM32H743 | Cortex-M7, 480 MHz, double-precision FPU | flagship FPV and ArduPilot flight controllers; Pixhawk 6 uses the H753 | NUCLEO-H743ZI2 | ST-LINK V3 (flashing and serial port); Ethernet |
| 2 | STM32H723/H725 | Cortex-M7, 550 MHz, double-precision FPU | newer H7 flight controllers | NUCLEO-H723ZG | ST-LINK V3; Ethernet |
| 3 | STM32F722 | Cortex-M7, 216 MHz, single-precision FPU | F7 flight controllers | NUCLEO-F722ZE | ST-LINK |
| 4 | STM32F405 | Cortex-M4F, 168 MHz | the most common FPV flight controller class (F4) | STM32F4DISCOVERY (F407, same family), or Adafruit Feather STM32F405 | ST-LINK, or USB DFU |
| 5 | STM32F411 | Cortex-M4F, 100 MHz | budget flight controllers, tiny whoops | NUCLEO-F411RE, or WeAct "Black Pill" | ST-LINK |
| 6 | Artery AT32F435 | Cortex-M4F, 288 MHz | the low-cost flight controllers Betaflight targets | AT-START-F435 | on-board AT-Link (CMSIS-DAP) |
| 7 | STM32G071 (ESC class; the AT32F421 is the same class) | Cortex-M0+, 64 MHz, no FPU | brushless ESCs running AM32 | NUCLEO-G071RB | ST-LINK; the true low end: every float is software |
| 8 | Raspberry Pi RP2350 | 2× Cortex-M33 at 150 MHz with single-precision FPU, or 2× RISC-V Hazard3 | hobby robotics | Raspberry Pi Pico 2 W | USB; Wi-Fi on the W; Arm and RISC-V cores on one chip |
| 9 | Espressif ESP32-S3 | 2× Xtensa LX7, 240 MHz, single-precision FPU | ExpressLRS hardware, ESP-Drone, low-cost robots | ESP32-S3-DevKitC-1 | built-in USB-JTAG and serial port; Wi-Fi |
| 10 | NXP i.MX RT1062 | Cortex-M7, 600 MHz, double-precision FPU | the fast crossover MCU in robotics | Teensy 4.1, or MIMXRT1060-EVKB | USB serial; Ethernet on the Teensy 4.1 (with a jack added) and the EVKB; on-board probe on the EVKB |

Together with the STM32H5F5, they span 64 MHz without an FPU up to 600 MHz with a double-precision FPU, the range that FPV and autopilot hardware uses.

The clocks, FPUs and devkit features in the table are from memory. Check each against its datasheet before it becomes a catalog entry in embodied-ai-schemas. Zephyr support is confirmed for the chips; check it for the Teensy 4.1 board itself.

## Workloads

- **gemm**, f32: n from 16 up to what three n × n matrices fit in RAM (n = 256 needs 786 KB).
- **ESKF step**, f32: the filter as `eaw-eskf` runs it.
- **MPC step**, f32: short horizons (N = 10 and 20, and 50 where it fits).
- **MTT step**, f32: small target counts.
- **f64** too, where it fits. On an MCU without a double-precision FPU, f64 is software, and the pages should show what that costs.
- **Not the transformer:** SmolVLM's smallest scheme is 109 MB, and synapse has no Zephyr port.

## Steps

1. **Toolchain.** Build MTL5 for the STM32H5F5 under Zephyr. Settle how MTL5's exceptions are handled there: exceptions turned on if the core allows it, or abort on error.
2. **Firmware.** Time each kernel with the cycle counter (DWT on the Cortex-M3 and up; the M0+ has none, so it uses a timer). Run warm-up updates before the timed ones, as on the host. Report latencies and precision against a double reference.
3. **Host harness.** The MCU host flashes each board, collects its runs and writes the result files.
4. **Catalog.** Add a machine entry per board in embodied-ai-schemas, with its peak: clock × FMAs a cycle (the STM32H5F5's is 0.5 GFLOP/s in f32).
5. **Pages.** The MCUs appear in each class's charts and in the ISR pipeline's summary figure, with a note on whether the power is the MCU's or the board's.
6. **The list.** Bring the boards above in one at a time, H7 first, on the same firmware and harness.
