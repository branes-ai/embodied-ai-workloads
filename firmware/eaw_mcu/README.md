# eaw_mcu: the workloads on the Arduino Ventuno Q's STM32H5F5

Issue 79. The firmware runs gemm, the ESKF step, the MSCKF frame, the MPC step and
the MTT frame on the Ventuno Q's microcontroller, a Cortex-M33 at 240 MHz with a
single-precision FPU, under Arduino's Zephyr core. It uses MTL5 without threads or
exceptions (stillwater-sc/mtl5 issue 1114), and the host workloads' own models: the
ESKF, MSCKF, MPC and MTT include `workloads/<name>/<name>.hpp`, so the MCU runs the
host's filters, controller and tracker on the host's inputs.

## Build and flash (on the Ventuno's Linux side)

```bash
MTL5=~/mtl5 firmware/eaw_mcu/build.sh    # arduino-cli, the arduino:zephyr core
firmware/eaw_mcu/flash.sh                 # OpenOCD over the GPIO SWD lines, no sudo
```

`MTL5` is an MTL5 tree with `include/` and the CMake-generated `mtl/version.hpp` (in
`generated/` or `build/include/`). `build.sh` writes `build/build_info.json`, which
the runner puts in each result.

`build.sh` also needs the host's C++20 compiler (`c++`, or `CXX`): every MSCKF run
starts from a converged state that a double filter of 50 features makes, about
1.6 MB, more than the MCU has. `host/msckf_snapshots.cpp` makes those states on the
host (the Ventuno's Linux side, so the MCU starts where that machine's own `eaw-msckf`
does), with its `converged()` and MTL5's generic kernels, for the sizes in
`MSCKF_SIZES` (`window:features`; by default `10:25 10:50 10:100 10:200 5:100`, about
200 KB of flash), and the firmware takes them from its flash. It refuses a size
without one. `eaw-msckf-check` (built with the workloads, run in CI) checks on the
host that the one-frame world and the flattened start state give the whole-period
world and `converged()`'s state bit for bit; the MCU's libm can still round the
world's sines and cosines differently in the last bits.

## Run

The firmware takes one command per run from the router's monitor
(`127.0.0.1:7500`). `eaw_mcu_run.py` sends it and writes a `BenchmarkResult`:

```bash
python3 firmware/eaw_mcu/eaw_mcu_run.py --workload eskf --format f32 --landmarks 8 --duration 20
python3 firmware/eaw_mcu/eaw_mcu_run.py --workload mpc --format f32 --horizon 20 --method riccati
python3 firmware/eaw_mcu/eaw_mcu_run.py --workload mtt --format f32 --targets 32 --batch stacked
python3 firmware/eaw_mcu/eaw_mcu_run.py --workload msckf --format f32 --features 100 --window 10 --eliminate qr
python3 firmware/eaw_mcu/eaw_mcu_run.py --workload gemm --format f64 --n 64
```

It is a workload binary as `power/run.py` expects one (it relays the timed
markers), so `power/run.py --machine arduino_ventuno_q_mcu ... -- python3
firmware/eaw_mcu/eaw_mcu_run.py ...` saves the result in `results/`.

## What a result measures

- **Time:** the DWT cycle counter around each update. Inputs the host makes before
  its timed loop (the ESKF's trajectory, the MSCKF's observations, the MPC's stage
  models and disturbances, the MTT's frames) are made on the MCU before each update,
  outside its timing: the MCU has no room for a period of them. Their time is in the window, not in the
  updates, which is why the utilization is below 1.
- **Percentiles:** count, mean, std, min and max cover every timed update; the
  percentiles come from an evenly spaced subsample (every stride-th update, the
  stride doubling as the 4096-sample buffer fills), and the notes say so.
- **Precision:** as on the host, against double for an f32 run, computed on the
  MCU (software double). gemm's reference is double-double. An f64 run of the ESKF,
  MPC or MTT has no wider format on the M33 and reports none; a run whose
  reference does not fit in RAM reports none and says why. The precision runs are
  long: 1 to 15 minutes, and the firmware sends progress lines meanwhile.
- **Failures:** without exceptions, a failure (a covariance that is not positive
  definite, tracks that lose their targets) prints an `eaw_mcu error` line and
  resets the MCU.
- **Power:** the board's only sensor is the INA232 on its supply input. The MCU's
  draw is below that input's idle drift (on a 20 s gemm the board read 8.52 W,
  against 8.66 W idle), so MCU results carry no power: run them with
  `power/run.py --power none`. The results pages say why.
