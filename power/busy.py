"""A GPU's busy time over a workload's timed window, for the XUE analysis.

The workload's runner records the CPU's busy time itself (its process CPU
time). For a device space the server is the GPU, and its busy time comes from
the GPU driver, which differs by platform:

- drm_fdinfo     Linux DRM drivers that report engine time per client (msm /
                 freedreno, amdgpu, i915, ...): the workload process's
                 drm-engine-* nanoseconds in /proc/PID/fdinfo, read at the
                 window's begin and end. Exact, and the process's own.
- kgsl_gpubusy   Qualcomm's KGSL driver: /sys/class/kgsl/kgsl-3d0/gpubusy is
                 the busy and total time of the driver's last window (about 1 s),
                 so it is sampled through the window and averaged. Device-wide.
- tegra_gpu_load Jetson: the GPU's load in sysfs, 0 to 1000, sampled through
                 the window and averaged. Device-wide.
- powermetrics   macOS: "GPU HW active residency" of each powermetrics sample
                 (the power backend's samples), averaged over the window.
                 Device-wide.

A GpuBusy is created before the workload starts, told the workload's pid, the
begin and end of its window, and then asked for (busy_s, source).
"""

import glob
import os
import re
import threading
import time


def covered_mean(samples, t0, t1, period_s):
    """The mean of the (time, value) samples taken between t0 and t1, or None unless
    they cover the window: no stretch longer than max(3 periods, 0.5 s) without a
    sample, at either end or between two samples. A sampler that stopped or stalled
    part way (powermetrics exiting, reads that failed) would otherwise give the mean of
    part of the window as the whole window's."""
    ts = sorted((t, v) for t, v in samples if t0 <= t <= t1)
    if not ts:
        return None
    slack = max(3 * period_s, 0.5)
    times = [t0] + [t for t, _ in ts] + [t1]
    if any(b - a > slack for a, b in zip(times, times[1:])):
        return None
    return sum(v for _, v in ts) / len(ts)

KGSL = "/sys/class/kgsl/kgsl-3d0/gpubusy"
TEGRA_LOADS = ("/sys/devices/platform/bus@0/17000000.gpu/load", "/sys/devices/gpu.0/load")
_ENGINE = re.compile(r"^drm-engine-(?!capacity-)([a-z0-9_-]+):\s*([0-9]+)\s*ns", re.M)
_CAPACITY = re.compile(r"^drm-engine-capacity-([a-z0-9_-]+):\s*([0-9]+)", re.M)
_CLIENT = re.compile(r"^drm-client-id:\s*(\S+)", re.M)
_PDEV = re.compile(r"^drm-pdev:\s*(\S+)", re.M)


def _read(path):
    with open(path) as f:
        return f.read()


def drm_engine_ns(pid, root="/proc"):
    """The process's busy time on each DRM engine, in ns: {engine: ns}, each engine's
    drm-engine-* time summed over the process's DRM clients and divided by the
    engine's capacity (its instances); None if it has none (no DRM file, or a driver
    that does not report engine time).

    Several descriptors can share one client (dup, fork): the DRM usage-stats contract
    says to count a (drm-pdev, drm-client-id) pair once. The engines are kept apart,
    since they run at the same time: see engine_busy_ns."""
    clients = {}
    for fd in glob.glob(os.path.join(root, str(pid), "fdinfo", "*")):
        try:
            text = _read(fd)
        except OSError:
            continue
        if "drm-driver:" not in text:
            continue
        times = {m.group(1): int(m.group(2)) for m in _ENGINE.finditer(text)}
        if not times:
            continue
        capacity = {m.group(1): max(1, int(m.group(2))) for m in _CAPACITY.finditer(text)}
        cid, pdev = _CLIENT.search(text), _PDEV.search(text)
        key = (pdev.group(1) if pdev else None, cid.group(1)) if cid else ("fd", fd)
        clients[key] = {e: ns / capacity.get(e, 1) for e, ns in times.items()}
    if not clients:
        return None
    engines = {}
    for per_engine in clients.values():
        for e, ns in per_engine.items():
            engines[e] = engines.get(e, 0) + ns
    return engines


def engine_busy_ns(begin, end):
    """The GPU's busy time between two drm_engine_ns snapshots, in ns: the largest of
    the engines' deltas, or None. The engines run at the same time, so their deltas are
    not added; the busiest engine's is a lower bound of the GPU's busy time, and exact
    on a one-engine driver such as msm's (Adreno). An engine that first appears at the
    end counts from 0. An engine missing at the end (its client closed), or one whose
    counter stepped back (the contract allows that for a while), gives no reading."""
    if begin is None or end is None:
        return None
    deltas = []
    for e, ns in end.items():
        d = ns - begin.get(e, 0)
        if d < 0:
            return None
        deltas.append(d)
    if any(e not in end for e in begin) or not deltas:
        return None
    return max(deltas)


class _Poller(object):
    """Reads a fraction (0..1) at a fixed rate in a background thread."""

    def __init__(self, read, period_s):
        self.read, self.period = read, period_s
        self.samples = []  # (perf_counter, fraction)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                v = self.read()
            except (OSError, ValueError):
                v = None
            if v is not None:
                self.samples.append((time.perf_counter(), v))
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        self._thread.join()

    def mean(self, t0, t1):
        return covered_mean(list(self.samples), t0, t1, self.period)


def kgsl_fraction(path=KGSL):
    """The busy fraction of KGSL's last completed window (about 1 s). The file holds
    that window's "busy total" (us) while the GPU works, and "0 0" while it is idle
    and clock-gated: an idle GPU, 0% busy, not a missing reading (measured on the
    IQ-8275 EVK; dropping those readings left gaps that rejected the window)."""
    busy, total = (int(x) for x in _read(path).split()[:2])
    return busy / total if total > 0 else 0.0


def tegra_fraction(path):
    return int(_read(path).strip()) / 1000.0


class GpuBusy(object):
    """The GPU's busy time over the timed window, from the first source this machine has.

    power_backend: the run's power backend; a powermetrics one supplies the Mac's
    GPU residency. proc_root and sys paths are parameters for the tests.
    """

    def __init__(self, power_backend=None, proc_root="/proc", kgsl=KGSL, tegra=TEGRA_LOADS):
        self.proc_root, self.pid = proc_root, None
        self.begin = self.end = None
        self._ns = {}
        self._poller, self.source = None, None
        self._pm = power_backend if getattr(power_backend, "name", "") == "powermetrics" else None
        tegra_path = next((p for p in tegra if os.path.exists(p)), None)
        if self._pm is not None:
            self.source = "powermetrics"
        elif os.path.exists(kgsl):
            self.source = "kgsl_gpubusy"
            self._poller = _Poller(lambda: kgsl_fraction(kgsl), 0.2)
        elif tegra_path:
            self.source = "tegra_gpu_load"
            self._poller = _Poller(lambda: tegra_fraction(tegra_path), 0.05)
        elif os.path.isdir(proc_root):
            self.source = "drm_fdinfo"   # confirmed at the window's begin

    def started(self, pid):
        self.pid = pid

    def mark(self, which, t):
        """The window's begin or end, at perf_counter t."""
        setattr(self, which, t)
        if self.source == "drm_fdinfo" and self.pid is not None:
            self._ns[which] = drm_engine_ns(self.pid, self.proc_root)

    def stop(self):
        if self._poller:
            self._poller.stop()

    def busy(self, window_s):
        """(busy seconds over the window, source), or None when this machine has no
        reading of it."""
        if self.begin is None or self.end is None or window_s <= 0:
            return None
        if self.source == "drm_fdinfo":
            ns = engine_busy_ns(self._ns.get("begin"), self._ns.get("end"))
            return None if ns is None else (ns * 1e-9, self.source)
        if self.source == "powermetrics":
            frac = self._pm.gpu_residency(self.begin, self.end)
        elif self._poller:
            frac = self._poller.mean(self.begin, self.end)
        else:
            return None
        return (None if frac is None else (frac * window_s, self.source))
