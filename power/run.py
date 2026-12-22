#!/usr/bin/env python3
"""Run one workload, sample its power, complete its result and save it.

    python3 power/run.py --machine nvidia_jetson_orin_nano_8gb --session 2026-12-12 \\
        --power jetson -- build/gcc/workloads/gemm/eaw-gemm --n 256 --duration 20

The workload binary (everything after --) writes an embodied_schemas
BenchmarkResult to stdout, and marks its timed updates on stderr with
"eaw: timed begin" and "eaw: timed end". This script:

1. measures the idle power for --idle seconds, when there is a power backend;
2. runs the binary, sampling power throughout, and takes the samples between
   the two markers;
3. adds the power: mean and peak over the timed window, the idle power, and
   the energy per update, (mean - idle) x window / updates;
4. adds what only the machine knows: the OS, the CPU governor, the power mode,
   whether the clocks were fixed (clocks) and this repository's commit;
5. validates the result against embodied_schemas and writes it to
   results/<machine>/<session>/.

One update of most workloads takes far less than the monitors' sampling
period, so the energy per update is only meaningful over a long window: use
--duration (seconds) on the binary, and --rate for a paced run at the
workload's loop rate.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import busy  # noqa: E402
import power  # noqa: E402

REPOSITORY = "https://github.com/branes-ai/embodied-ai-workloads"
MIN_SAMPLES = 10


def _quiet(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def repo_commit():
    """This repository's commit, with -dirty when the tree has changes."""
    sha = _quiet(["git", "-C", ROOT, "rev-parse", "HEAD"])
    if not sha:
        return None
    dirty = _quiet(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"])
    return sha + ("-dirty" if dirty else "")


def os_version():
    if platform.system() == "Darwin":
        return "macOS %s" % platform.mac_ver()[0]
    pretty = None
    text = _read("/etc/os-release") or ""
    m = re.search(r'^PRETTY_NAME="?([^"\n]*)"?', text, re.M)
    if m:
        pretty = m.group(1)
    return "%s, %s %s" % (pretty or platform.system(), platform.system(), platform.release())


def cpu_governor():
    return _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


CPUFREQ = "/sys/devices/system/cpu"
DEVFREQ = "/sys/class/devfreq"


def _pinned(folder, low, high):
    """Whether a frequency domain's floor equals its ceiling, or None if unreadable. A
    limit of 0 is unset (devfreq's "the user does not care"): the domain can still scale."""
    lo, hi = _read(os.path.join(folder, low)), _read(os.path.join(folder, high))
    if lo is None or hi is None:
        return None
    return lo == hi and lo != "0"


# The GPU's devfreq node: "17000000.gpu" on JetPack 6, named for the GPU on earlier
# releases (17000000.ga10b on Orin, 17000000.gv11b on Xavier); other GPUs' nodes end in gpu.
JETSON_GPUS = ("ga10b", "gv11b", "gp10b", "gm20b")


def _is_gpu(node):
    return node.endswith("gpu") or node.rsplit(".", 1)[-1] in JETSON_GPUS


def _list(folder):
    """A folder's entries, sorted, or None when it is missing or can't be listed."""
    try:
        return sorted(os.listdir(folder))
    except OSError:
        return None


def clocks(cpufreq=CPUFREQ, devfreq=DEVFREQ):
    """"fixed" when every CPU's and every GPU's clock floor equals its ceiling (as
    jetson_clocks leaves them), "dvfs" when a governor may scale any of them, None when
    there is no cpufreq to read (macOS) or a folder can't be listed. Read from sysfs, so it
    needs no root; the memory clock is readable only by root and is left out. It never
    raises: the run's result is saved without it rather than lost."""
    cpus, gpus = _list(cpufreq), _list(devfreq)
    if cpus is None or (gpus is None and os.path.exists(devfreq)):
        return None
    domains = []
    for d in cpus:
        folder = os.path.join(cpufreq, d, "cpufreq")
        # An offline CPU, or one cpufreq doesn't scale, has no clock to read: skip it.
        if not re.match(r"cpu\d+$", d) or _read(os.path.join(cpufreq, d, "online")) == "0" \
                or not os.path.isdir(folder):
            continue
        domains.append(_pinned(folder, "scaling_min_freq", "scaling_max_freq"))
    for d in gpus or []:
        if _is_gpu(d):
            domains.append(_pinned(os.path.join(devfreq, d), "min_freq", "max_freq"))
    # An active domain whose limits can't be read could be scaled: the setting is unknown.
    if not domains or None in domains:
        return None
    return "fixed" if all(domains) else "dvfs"


def jetson_power_mode():
    """The nvpmodel mode's name, as `nvpmodel -q` prints it, or None."""
    out = _quiet(["nvpmodel", "-q"])
    m = re.search(r"NV Power Mode:\s*(\S+)", out)
    return m.group(1) if m else None


def safe_name(result):
    """A file name for a result: its id, without the machine and the slashes."""
    c = result["conditions"]
    params = "_".join("%s%s" % (k, v) for k, v in sorted((c.get("parameters") or {}).items()))
    stamp = result["timestamp"].replace("-", "").replace(":", "")
    parts = [result["model_id"], c.get("backend"), c.get("memory_space"), result["variant"], params,
             stamp]
    return re.sub(r"[^A-Za-z0-9_.=-]", "-", "_".join(p for p in parts if p)) + ".json"


def unique_path(path):
    """path, or path with -2, -3, ... before .json: two runs in one second never share a file."""
    base, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(path):
        k += 1
        path = "%s-%d%s" % (base, k, ext)
    return path


def energy_per_update_mj(mean_w, idle_w, window_s, updates):
    """(mean - idle) x window / updates, in millijoules; mean x ... without idle."""
    if updates <= 0 or window_s <= 0:
        return None
    above = mean_w - (idle_w or 0.0)
    return above * window_s / updates * 1e3


def add_power(result, be, samples, idle, window_s, error=None):
    """Fill result["power"] from the window's samples; return a note on what was done.

    window_s is the timed window's length as the workload measured it. A
    sampling error leaves the power out: partial samples are not the window's.
    """
    updates = result["conditions"]["test_iterations"]
    if error is not None:
        return "power not recorded: sampling failed: %s" % error
    if len(samples) < MIN_SAMPLES:
        return ("power not recorded: %d samples in the %.3f s timed window (need %d); "
                "run longer with --duration" % (len(samples), window_s, MIN_SAMPLES))
    mean_w = sum(samples) / len(samples)
    idle_w = idle["mean_w"] if idle else None
    result["power"] = {
        "mean_watts": mean_w,
        "peak_watts": max(samples),
        "idle_watts": idle_w,
        "energy_per_inference_mj": energy_per_update_mj(mean_w, idle_w, window_s, updates),
        "source": be.source,
        "scope": be.scope,
        "rail": be.total_rail if be.scope == "rail" else None,
        "idle_subtracted": idle_w is not None,
    }
    note = "power: %d samples of %s (%s) over %.3f s" % (len(samples), be.name, be.total_rail,
                                                        window_s)
    if be.name == "file":
        note += ", read from %s" % be.path
    return note


def add_gpu_utilization(result, gpu, window_s, device=None):
    """On a device space the server is the GPU. The runner leaves the result's
    utilization out and reports the work per update and the host's CPU time on its
    "eaw: device work" line (device: {"work", "cpu_s", "cores"}); this builds the GPU's
    utilization from them and the GPU's busy time over the window. The host's CPU time
    goes to the notes. Without a GPU reading, there is no utilization: the CPU's would
    be measured against the wrong server."""
    if (result.get("conditions") or {}).get("memory_space") in (None, "host"):
        return
    # A workload that timed the GPU itself (gpu_timestamps: its own dispatches, by
    # kernel) keeps that utilization; the driver's device-wide reading goes to the notes.
    own = result.get("utilization")
    own = own if isinstance(own, dict) and own.get("source") == "gpu_timestamps" else None
    result["utilization"] = own
    if not device:
        return
    host = "host CPU time %.3f s" % device["cpu_s"] + (
        " over %d cores" % device["cores"] if device["cores"] > 0 else "")
    result["notes"] = "; ".join(x for x in (result.get("notes"), host) if x)
    reading = gpu.busy(window_s) if gpu else None
    if reading is None:
        return
    busy_s, source = reading
    if own is not None:
        driver = "the driver's GPU busy time %.3f s (%s)" % (busy_s, source)
        result["notes"] = "; ".join(x for x in (result.get("notes"), driver) if x)
        return
    result["utilization"] = {"operator": "fma", "work_per_update": device["work"],
                             "server": "gpu", "server_units": 1, "window_s": window_s,
                             "busy_s": busy_s, "utilization": busy_s / window_s,
                             "source": source}


_DEVICE = re.compile(r"^eaw: device work (\S+) cpu_s (\S+) cores (\d+)")


def run_workload(cmd, gpu=None, device=None):
    """Run cmd; return (stdout, perf_counter at the begin and end markers, the
    window's length as the workload reported it). gpu, a busy.GpuBusy, is told the
    process and the window's marks as they arrive. device, a dict, receives the
    runner's "eaw: device work" line: work, cpu_s and cores."""
    marks = {}
    # EAW_SYNC: the runner waits after each marker for a line on stdin, sent once the
    # snapshot is taken, so the GPU counters bound exactly the timed window.
    env = dict(os.environ, EAW_SYNC="1")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)

    def ack():
        try:
            proc.stdin.write("\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass   # the workload exited, or does not wait
    if gpu:
        gpu.started(proc.pid)
    out = []
    reader = threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True)
    reader.start()
    for line in proc.stderr:
        t = time.perf_counter()
        if line.startswith("eaw: timed begin"):
            marks["begin"] = t
            if gpu:
                gpu.mark("begin", t)
            ack()
        elif line.startswith("eaw: timed end"):
            marks["end"] = t
            if gpu:
                gpu.mark("end", t)
            ack()
            marks["wall"] = float(line.split()[3])
        elif _DEVICE.match(line):
            m = _DEVICE.match(line)
            if device is not None:
                device.update(work=float(m.group(1)), cpu_s=float(m.group(2)),
                              cores=int(m.group(3)))
        else:
            sys.stderr.write(line)
    proc.wait()
    reader.join()
    try:
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    if proc.returncode != 0:
        raise SystemExit("workload failed (exit %d): %s" % (proc.returncode, " ".join(cmd)))
    if "begin" not in marks or "end" not in marks:
        raise SystemExit("the workload printed no timed begin/end markers")
    return "".join(out), marks["begin"], marks["end"], marks["wall"]


def add_machine_conditions(result, power_mode=None, clock_policy=None):
    """Add what only this machine knows: its OS, CPU governor, power mode and clocks.

    A key the workload already set is kept, None included: a workload that runs
    on another processor than this one (the MCU firmware's runner, issue 79)
    states its own, and this machine's would describe the wrong processor."""
    cond = result["conditions"]
    host = {
        "os_version": os_version,
        "cpu_governor": cpu_governor,
        "power_mode": lambda: power_mode or jetson_power_mode(),
        "clocks": lambda: clock_policy or clocks(),
    }
    for key, value in host.items():
        if key not in cond:
            cond[key] = value()


def validate(result):
    """Validate against embodied_schemas.BenchmarkResult; raise on an invalid result."""
    from embodied_schemas import BenchmarkResult

    BenchmarkResult.model_validate(result)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--machine", required=True,
                    help="hardware id (embodied_schemas catalog id where there is one)")
    ap.add_argument("--session", required=True, help="session folder name, e.g. 2026-12-12")
    ap.add_argument("--power", default="none",
                    help="jetson, rapl, ina232, powermetrics, file:PATH[:SCALE] or none")
    ap.add_argument("--idle", type=float, default=10.0, help="idle measurement, seconds")
    ap.add_argument("--rate", type=float, default=50.0, help="power sampling rate, Hz")
    ap.add_argument("--power-mode", help="power mode label (default: nvpmodel's, on a Jetson)")
    ap.add_argument("--clocks", choices=("fixed", "dvfs"),
                    help="clock setting (default: read from sysfs: fixed when every CPU and GPU "
                         "clock's floor equals its ceiling, as jetson_clocks leaves them)")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"), help="results folder")
    ap.add_argument("--no-validate", action="store_true",
                    help="skip validation (no embodied_schemas on this machine)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- the workload command")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("give the workload command after --")
    cmd = cmd + ["--machine", args.machine]

    be = power.backend(args.power)
    sampler = None
    try:
        try:
            idle, idle_error = power.measure_idle(be, args.idle, args.rate), None
        except RuntimeError as e:
            idle, idle_error = None, e
        sampler = power.Sampler(be, args.rate).start() if be.name != "none" else None
        gpu, device = busy.GpuBusy(be), {}
        try:
            stdout, t0, t1, wall_s = run_workload(cmd, gpu, device)
        finally:
            gpu.stop()
    finally:
        if sampler:
            sampler.stop()
        be.close()
    result = json.loads(stdout)
    add_gpu_utilization(result, gpu, wall_s, device)

    notes = [result.get("notes")] if result.get("notes") else []
    if sampler:
        notes.append(add_power(result, be, sampler.window(t0, t1), idle, wall_s,
                               idle_error or sampler.error))
    result["notes"] = "; ".join(notes) or None

    add_machine_conditions(result, args.power_mode, args.clocks)
    rep = result.setdefault("reproducibility", {})
    rep["commit"] = repo_commit()
    rep["repository"] = REPOSITORY

    if not args.no_validate:
        validate(result)
    folder = os.path.join(args.results, args.machine, args.session)
    os.makedirs(folder, exist_ok=True)
    path = unique_path(os.path.join(folder, safe_name(result)))
    with open(path, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
