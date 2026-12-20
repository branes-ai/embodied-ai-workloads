#!/usr/bin/env python3
"""Run one eaw_mcu firmware run on the MCU and write its BenchmarkResult (issue 79).

    python3 firmware/eaw_mcu/eaw_mcu_run.py --machine arduino_ventuno_q_mcu \\
        --workload gemm --format f32 --n 64 [--warmup 10] [--updates U | --duration S]

It is a workload binary as power/run.py expects one, so a saved run is (with no
power: the board's INA232 cannot resolve the MCU's draw, see the README)

    python3 power/run.py --machine arduino_ventuno_q_mcu --session <s> --power none -- \\
        python3 firmware/eaw_mcu/eaw_mcu_run.py --workload gemm --format f32 --n 64 --duration 20

The firmware (eaw_mcu.ino, flashed with flash.sh) listens on the router's monitor,
127.0.0.1:7500 on the Linux side. This script sends it one command, relays its
"timed begin" and "timed end" markers to stderr as the runner's own (waiting for
power/run.py's acknowledgement under EAW_SYNC, as the runner does), and builds
the result from the firmware's line: the latency from its DWT cycle counts at its
clock, the precision it measured against its double-double reference, and the
utilization from the cycles inside the timed updates.

The build's details (compiler flags, the MTL5 commit) come from the
build_info.json that build.sh writes next to the firmware.
"""

import argparse
import datetime
import json
import math
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MONITOR = ("127.0.0.1", 7500)
VERSION_FILE = os.path.join(ROOT, "CMakeLists.txt")

# The workloads the firmware runs: their size parameter, their input shape and
# their work per update in flops (the XUE analysis's operator count).
WORKLOADS = {
    "gemm": {
        "size": "n",
        "shape": lambda n: [n, n],
        "work": lambda n: 2.0 * n ** 3,
    },
    # workloads/eskf/eskf.hpp's flops_per_update, with m = 3k rows and NX = 15.
    # workloads/mpc/mpc.hpp's flops_per_step.
    "mpc": {
        "size": "horizon",
        "shape": lambda n: [4 * n, 12 * n],
        "work": None,   # by method: mpc_work()
    },
    # The tracker counts its own work (it depends on the tracks each frame
    # assigns); the firmware reports it.
    "mtt": {
        "size": "targets",
        # [6 N, detections], with mtt.hpp's detections: round(0.9 N) + ceil(N / 4).
        "shape": lambda n: [6 * n, int(0.9 * n + 0.5) + (n + 3) // 4],
        "work": None,
    },
    # workloads/msckf/msckf.hpp: the firmware reports flops_per_step for the
    # window and the elimination; the shape is [15 + 6W states, 2WL rows].
    "msckf": {
        "size": "features",
        "shape": None,   # by window: msckf_shape()
        "work": None,
    },
    "eskf": {
        "size": "landmarks",
        "shape": lambda k: [15, 3 * k],
        "work": lambda k: (4 * 2 * 15 ** 3 + (2 * 15 ** 2 * 3 + 2 * 15) * (3 * k)
                           + (4 * 15) * (3 * k) ** 2 + (3 * k) ** 3 / 3),
    },
}


class Monitor(object):
    """Lines from, and commands to, the firmware through the router's monitor."""

    def __init__(self, address=None, timeout=5.0):
        self.sock = socket.create_connection(address or MONITOR, timeout=timeout)
        self.buf = b""

    def send(self, line):
        self.sock.sendall((line + "\n").encode())

    def line(self, timeout):
        """The next line, without its newline; None after timeout seconds of silence."""
        end = time.time() + timeout
        while b"\n" not in self.buf:
            left = end - time.time()
            if left <= 0:
                return None
            self.sock.settimeout(left)
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                return None
            if not data:
                raise SystemExit("the router closed the monitor connection")
            self.buf += data
            end = time.time() + timeout   # silence, not total time
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode(errors="replace").rstrip("\r")


def handshake(mon, tries=5):
    """Wait for the firmware's ready line; return its clock in Hz."""
    for _ in range(tries):
        mon.send("hello")
        while True:
            line = mon.line(2.0)
            if line is None:
                break
            if line.startswith("eaw_mcu ready"):
                return int(line.split("clock_hz=")[1])
    raise SystemExit("no eaw_mcu firmware answers on the router's monitor (flash it with flash.sh)")


def percentile(sorted_values, p):
    """numpy's default: linear interpolation between closest ranks."""
    r = p / 100.0 * (len(sorted_values) - 1)
    lo = int(math.floor(r))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (r - lo) * (sorted_values[hi] - sorted_values[lo])


def latency(run):
    """The schema's latency, in ms, from the run's cycle statistics."""
    to_ms = 1e3 / run["clock_hz"]
    n = run["updates"]
    mean = run["total"] / n
    var = (run["sum_sq"] - run["total"] ** 2 / n) / (n - 1) if n > 1 else 0.0
    sub = sorted(run["cycles"])
    out = {"mean_ms": mean * to_ms, "std_ms": math.sqrt(max(var, 0.0)) * to_ms,
           "min_ms": run["min"] * to_ms, "max_ms": run["max"] * to_ms}
    for p in (50, 90, 95, 99):
        out["p%d_ms" % p] = percentile(sub, p) * to_ms
    return out


def utilization(run, work):
    """The XUE analysis's utilization: the cycles inside the timed updates over the
    window. The MCU has one core and nothing else runs on it but Zephyr's idle."""
    busy = run["total"] / run["clock_hz"]
    window = run["wall_s"]
    return {"operator": "fma", "work_per_update": work, "server": "cpu", "server_units": 1,
            "window_s": window, "busy_s": busy, "utilization": busy / window,
            "source": "counters"}


def mpc_work(horizon, method):
    """workloads/mpc/mpc.hpp's flops_per_step (12 states, 4 inputs)."""
    N, nx, nu = float(horizon), 12.0, 4.0
    if method == "condensed":
        n, r = nu * N, nx * N
        return 2 * nx * nx * n * (N - 1) + 2 * n * n * r + n ** 3 / 3 + 2 * n * r + 2 * n * n
    stage = 2 * nu * nx * nx + 2 * nu * nu * nx + 2 * nu * nx * nx + nu ** 3 / 3 + 2 * nx * nu * nu
    above = 4 * nx ** 3 + 2 * nx * nx * nu
    return N * stage + (N - 1) * above + 2 * nu * nx


def msckf_shape(params):
    """eaw-msckf's input shape: [states, measurement rows] = [15 + 6W, 2WL]."""
    W, L = params["window"], params["features"]
    return [15 + 6 * W, 2 * W * L]


def work_of(args, run):
    w = WORKLOADS[args.workload]
    size = run["parameters"][w["size"]]
    if "work" in run:
        return run["work"]
    if args.workload == "mpc":
        return mpc_work(size, run["parameters"]["method"])
    return w["work"](size)


def precision(args, run):
    """The run's precision; None when the MCU had no wider reference (an f64 ESKF)."""
    p = run["precision"]
    if not p["reference_format"]:
        return None
    return {"number_format": args.format, "reference_format": p["reference_format"],
            "max_abs_error": p["max_abs_error"], "max_rel_error": p["max_rel_error"],
            "norm": p["norm"]}


def eaw_version():
    try:
        with open(VERSION_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("project(") and "VERSION" in line:
                    return line.split("VERSION")[1].split()[0].strip(")")
    except OSError:
        pass
    return "0.0.0"


def build_info(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        raise SystemExit("no %s: build the firmware with build.sh" % path)


def wait_ack():
    """Under EAW_SYNC, power/run.py answers each marker once its snapshot is taken."""
    if os.environ.get("EAW_SYNC") == "1":
        sys.stdin.readline()


def result(args, run, info, command):
    w = WORKLOADS[args.workload]
    size = run["parameters"][w["size"]]
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = run["parameters"]
    rid = "/".join([args.workload, args.machine, "cpu", "host", args.format] +
                   ["%s=%s" % (k, v) for k, v in params.items()] + [ts])
    notes = ("timed %d updates in %.6f s on the MCU's DWT cycle counter at %.0f MHz"
             % (run["updates"], run["wall_s"], run["clock_hz"] / 1e6))
    if not run["precision"]["reference_format"]:
        notes += "; no precision: " + (run["precision"]["norm"] or "no reference")
    if run["stride"] > 1:
        notes += ("; percentiles from every %d-th update (%d of %d), mean, std, min "
                  "and max from all" % (run["stride"], len(run["cycles"]), run["updates"]))
    deps = {"mtl5": info.get("mtl5", "unknown"),
            "arduino_zephyr_core": info.get("core", "unknown")}
    return {
        "id": rid,
        "model_id": args.workload,
        "hardware_id": args.machine,
        "variant": args.format,
        "conditions": {
            "batch_size": 1,
            "input_shape": msckf_shape(params) if args.workload == "msckf" else w["shape"](size),
            "warmup_iterations": run["warmup"],
            "test_iterations": run["updates"],
            "runtime_version": "MTL5 generic, serial (MTL5_HAS_THREADS=0, no exceptions)",
            "backend": "cpu",
            "memory_space": "host",
            "parameters": params,
            # The MCU's own, so power/run.py does not add the Linux side's: Zephyr
            # under Arduino's core, and no governor, power mode or clock policy
            # (the core sets 240 MHz at boot).
            "os_version": "Zephyr, Arduino zephyr core %s" % info.get("core", "unknown"),
            "cpu_governor": None,
            "power_mode": None,
            "clocks": None,
            "compiler": run["compiler"],
            "compiler_flags": info.get("flags", ""),
            "threads": 1,
        },
        "latency": latency(run),
        "precision": precision(args, run),
        "utilization": utilization(run, work_of(args, run)),
        # power/run.py adds this repository's commit and URL.
        "reproducibility": {"script": command, "dependencies": deps},
        "timestamp": ts,
        "benchmark_version": eaw_version(),
        "notes": notes,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--machine", default="arduino_ventuno_q_mcu")
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--format", required=True, choices=["f32", "f64"])
    ap.add_argument("--n", type=int, help="gemm: the matrices' order")
    ap.add_argument("--landmarks", type=int, help="eskf: landmarks (3 measurement rows each)")
    ap.add_argument("--horizon", type=int, help="mpc: stages in the horizon")
    ap.add_argument("--method", choices=["condensed", "riccati"], help="mpc: the solve (default condensed)")
    ap.add_argument("--targets", type=int, help="mtt: targets (and tracks)")
    ap.add_argument("--batch", choices=["loop", "stacked"], help="mtt: how the filters run (default loop)")
    ap.add_argument("--features", type=int, help="msckf: features each frame")
    ap.add_argument("--window", type=int, default=10, help="msckf: cloned poses (default 10)")
    ap.add_argument("--eliminate", choices=["qr", "schur"], help="msckf: the feature elimination (default qr)")
    ap.add_argument("--warmup", type=int, default=10)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--updates", type=int, help="timed updates (default 10)")
    group.add_argument("--duration", type=float, help="seconds of timed updates, at least 10")
    ap.add_argument("--build-info", default=os.path.join(HERE, "build", "build_info.json"))
    ap.add_argument("--out", default="-")
    args = ap.parse_args(argv)

    w = WORKLOADS[args.workload]
    size = getattr(args, w["size"])
    if size is None or size <= 0:
        ap.error("--%s is required for %s" % (w["size"], args.workload))
    if args.workload == "msckf" and not 2 <= args.window <= 64:
        ap.error("--window must be 2 to 64")
    if args.warmup < 0:
        ap.error("--warmup must be 0 or more")
    if args.updates is not None and args.updates < 1:
        ap.error("--updates must be 1 or more")
    if args.duration is not None and not (0 <= args.duration <= 86400):
        ap.error("--duration must be 0 to 86400 s")
    min_updates = args.updates if args.updates else 10
    duration = args.duration if args.duration else 0.0
    info = build_info(args.build_info)

    mon = Monitor()
    handshake(mon)
    command = "run %s %s %d %d %d %.3f" % (args.workload, args.format, size, args.warmup,
                                            min_updates, duration)
    if args.workload == "mpc":
        command += " " + (args.method or "condensed")
    elif args.workload == "mtt":
        command += " " + (args.batch or "loop")
    elif args.workload == "msckf":
        command += " %s %d" % (args.eliminate or "qr", args.window)
    mon.send(command)
    # A run can be long (one f64 gemm at n=128 is about 2 s): wait on silence.
    silence = max(120.0, duration + 60.0)
    run = None
    while run is None:
        line = mon.line(silence)
        if line is None:
            raise SystemExit("the firmware went silent during: %s" % command)
        if line.startswith("eaw_mcu timed begin"):
            sys.stderr.write("eaw: timed begin\n")
            sys.stderr.flush()
            wait_ack()
        elif line.startswith("eaw_mcu timed end"):
            sys.stderr.write("eaw: timed end %s\n" % line.split()[3])
            sys.stderr.flush()
            wait_ack()
        elif line.startswith("eaw_mcu working"):
            pass   # progress: only its arrival matters, it resets the silence
        elif line.startswith("eaw_mcu error"):
            raise SystemExit(line)
        elif line.startswith('{"eaw_mcu"'):
            try:
                run = json.loads(line)
            except ValueError as e:
                raise SystemExit("the firmware's run line is not JSON (%s): %s" % (e, line[:200]))
        elif line:
            sys.stderr.write("mcu: %s\n" % line)
    if "skipped" in run:
        raise SystemExit("%s %s %s: %s" % (args.workload, args.format, run["parameters"],
                                           run["skipped"]))
    script = " ".join(["firmware/eaw_mcu/eaw_mcu_run.py"] + (argv if argv is not None else sys.argv[1:]))
    r = result(args, run, info, script)
    text = json.dumps(r, indent=2) + "\n"
    if args.out in ("", "-"):
        sys.stdout.write(text)
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
