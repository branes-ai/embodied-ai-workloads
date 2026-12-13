"""Power and temperature sampling for the workload runs.

Adapted from branes-ai/mission-capability's bench/power.py (a0e9b3d): the
same backends, plus each one's embodied_schemas PowerSource and PowerScope,
and samples() for the power of one time window.

Backends, chosen with --power:

- jetson   on-module INA3221 monitors. Orin (JetPack 5/6) exposes hwmon files
           in*_label / in*_input [mV] / curr*_input [mA]; the original Nano
           (JetPack 4) exposes iio files rail_name_N / in_power N_input [mW].
           The 'total' is the module input rail (VDD_IN, POM_5V_IN, or
           VIN_SYS_5V0 on AGX Orin); every rail is recorded.
- rapl     Intel RAPL package energy counter. CPU package only, not the board;
           the counter is usually root-readable only.
- ina232   an INA232 monitor on the board's supply input, found by its hwmon
           name (Arduino Ventuno Q: the 20 V USB-C input). The whole board.
- powermetrics
           macOS powermetrics: the SoC's CPU + GPU + ANE power, not the memory
           or the board. Needs root, so it runs as `sudo -n powermetrics`; allow
           that one command without a password in /etc/sudoers.d.
- file:PATH[:SCALE]
           any sysfs file that reports power; SCALE converts to W (default
           1e-6, for microwatts). For boards with no on-board monitor, such as
           most Qualcomm Dragonwing kits, use an external USB or shunt logger
           and merge its CSV with bench/to_compute.py --power-csv instead.
- none     no power sampling.

The total is the module's input rail on a Jetson, the board's input on an
INA232 board, and the package on x86 and Apple silicon.
power/run.py subtracts the idle power from it for the energy per update.
"""

import glob
import os
import re
import subprocess
import threading
import time

import busy  # the sibling module, for covered_mean; it imports nothing of this one


def _read(path):
    with open(path) as f:
        return f.read().strip()


class Backend(object):
    name = "none"
    total_rail = None
    source = None  # embodied_schemas PowerSource value
    scope = None   # embodied_schemas PowerScope value

    def read(self):
        """Return (total power [W] or None, {rail: W})."""
        return None, {}

    def close(self):
        """Release whatever the backend holds (a child process, for powermetrics)."""


class FileBackend(Backend):
    def __init__(self, path, scale=1e-6):
        self.name, self.path, self.scale = "file", path, scale
        self.total_rail = os.path.basename(path)
        # What the file measures is not known here; the result names the file in its notes.

    def read(self):
        w = float(_read(self.path)) * self.scale
        return w, {self.total_rail: w}


class RaplBackend(Backend):
    """Differentiates the package energy counter between reads."""

    name, total_rail = "rapl", "package-0"
    source, scope = "rapl", "package"

    def __init__(self, root="/sys/class/powercap/intel-rapl:0"):
        self.energy = os.path.join(root, "energy_uj")
        self.wrap = float(_read(os.path.join(root, "max_energy_range_uj")))
        self.last = None
        _read(self.energy)  # fail now, not in the sampling thread, if unreadable

    def read(self):
        e, t = float(_read(self.energy)), time.perf_counter()
        last, self.last = self.last, (e, t)
        if last is None or t <= last[1]:
            return None, {}
        de = e - last[0]
        if de < 0:
            de += self.wrap
        w = de * 1e-6 / (t - last[1])
        return w, {self.total_rail: w}


TOTAL_RAILS = ("VDD_IN", "POM_5V_IN", "VIN_SYS_5V0", "VIN")


class JetsonBackend(Backend):
    name = "jetson"
    source, scope = "ina3221", "module"

    def __init__(self, root="/sys/bus/i2c/drivers"):
        self.rails = []  # (label, reader)
        for hw in sorted(glob.glob(os.path.join(root, "ina3221", "*", "hwmon", "hwmon*"))):
            for lab in sorted(glob.glob(os.path.join(hw, "in*_label"))):
                ch = os.path.basename(lab)[2:-6]
                label = _read(lab)
                v, i = os.path.join(hw, "in%s_input" % ch), os.path.join(hw, "curr%s_input" % ch)
                if label.lower().startswith("sum of") or not os.path.exists(i):
                    continue
                self.rails.append((label, (lambda v=v, i=i: float(_read(v)) * float(_read(i)) * 1e-6)))
        for dev in sorted(glob.glob(os.path.join(root, "ina3221x", "*", "iio:device*"))):
            for name in sorted(glob.glob(os.path.join(dev, "rail_name_*"))):
                ch = name.rsplit("_", 1)[1]
                p = os.path.join(dev, "in_power%s_input" % ch)
                self.rails.append((_read(name), (lambda p=p: float(_read(p)) * 1e-3)))
        if not self.rails:
            raise RuntimeError("no INA3221 rails found under %s" % root)
        labels = [l for l, _ in self.rails]
        self.total_rail = next((r for r in TOTAL_RAILS if r in labels), None)

    def read(self):
        rails = {label: f() for label, f in self.rails}
        total = rails[self.total_rail] if self.total_rail else sum(rails.values())
        return total, rails


class Ina232Backend(Backend):
    """An INA232 on the board's supply input: hwmon power1_input, in microwatts."""

    name, total_rail = "ina232", "board input"
    source, scope = "ina232", "board"

    def __init__(self, root="/sys/class/hwmon"):
        self.path = None
        for d in sorted(glob.glob(os.path.join(root, "hwmon*"))):
            try:
                if _read(os.path.join(d, "name")) == "ina232":
                    self.path = os.path.join(d, "power1_input")
                    break
            except OSError:
                continue
        if self.path is None:
            raise RuntimeError("no hwmon device named ina232 under %s" % root)
        _read(self.path)  # fail now, not in the sampling thread, if unreadable

    def read(self):
        w = float(_read(self.path)) * 1e-6
        return w, {self.total_rail: w}


class PowermetricsBackend(Backend):
    """macOS powermetrics, read as it prints, one sample per interval.

    Each powermetrics sample is the average over its interval; read() returns
    the samples that arrived since the last read (their mean), or None. A
    sample is timed when it is read, so the window's edges are uncertain by
    about one interval (100 ms by default): 1% of a 10 s window.
    """

    name, total_rail = "powermetrics", "CPU + GPU + ANE"
    source, scope = "powermetrics", "package"
    _rail = re.compile(r"^(CPU|GPU|ANE) Power:\s*([0-9.]+)\s*mW")
    _combined = re.compile(r"^Combined Power[^:]*:\s*([0-9.]+)\s*mW")
    _residency = re.compile(r"^GPU HW active residency:\s*([0-9.]+)%")

    # The exact command, so the sudoers rule can allow it and nothing else
    # (docs/getting-started/running.md); change both together.
    COMMAND = ["sudo", "-n", "/usr/bin/powermetrics", "--samplers", "cpu_power,gpu_power",
               "-i", "100"]

    def __init__(self, cmd=None, first_sample_s=10.0):
        self.cmd = cmd or list(self.COMMAND)
        self._ended = False  # the process's output has ended
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True)
        self._lock = threading.Lock()
        self._new = []  # (W, {rail: W}) not yet read
        self._gpu_active = []  # (perf_counter when read, the GPU's active fraction)
        self._reader = threading.Thread(target=self._loop, daemon=True)
        self._reader.start()
        deadline = time.monotonic() + first_sample_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._new:
                    return
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        err = self.proc.stderr.read() if self.proc.poll() is not None else ""
        self.close()
        raise RuntimeError("powermetrics gave no sample (%s); it needs root: allow "
                           "'/usr/bin/powermetrics' without a password in /etc/sudoers.d"
                           % (err.strip() or "no output"))

    def _loop(self):
        rails = {}
        for line in self.proc.stdout:
            line = line.strip()
            m = self._rail.match(line)
            if m:
                rails[m.group(1)] = float(m.group(2)) * 1e-3
                continue
            m = self._residency.match(line)
            if m:
                with self._lock:
                    self._gpu_active.append((time.perf_counter(), float(m.group(1)) / 100.0))
                continue
            m = self._combined.match(line)
            if m:
                with self._lock:
                    self._new.append((float(m.group(1)) * 1e-3, dict(rails)))
                rails = {}
        self._ended = True

    def read(self):
        """The mean of the samples since the last read, or None; raises once powermetrics
        has stopped, so a run it did not cover to the end records no power."""
        with self._lock:
            new, self._new = self._new, []
        if not new:
            if self._ended:
                raise RuntimeError("powermetrics stopped (exit code %s)" % self.proc.poll())
            return None, {}
        total = sum(w for w, _ in new) / len(new)
        rails = {}
        for _, r in new:
            for k, v in r.items():
                rails.setdefault(k, []).append(v)
        return total, {k: sum(v) / len(v) for k, v in rails.items()}

    def gpu_residency(self, t0, t1):
        """The mean GPU active residency (0..1) of the samples read between t0 and t1
        (perf_counter), or None, also when they do not cover the window (powermetrics
        stopped part way). A sample is timed when read, as the power is."""
        with self._lock:
            samples = list(self._gpu_active)
        return busy.covered_mean(samples, t0, t1, 0.1)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def backend(spec):
    if spec in (None, "none"):
        return Backend()
    if spec == "jetson":
        return JetsonBackend()
    if spec == "rapl":
        return RaplBackend()
    if spec == "ina232":
        return Ina232Backend()
    if spec == "powermetrics":
        return PowermetricsBackend()
    if spec.startswith("file:"):
        parts = spec[5:].split(":")
        return FileBackend(parts[0], float(parts[1]) if len(parts) > 1 else 1e-6)
    raise ValueError("unknown power backend %r (jetson, rapl, ina232, powermetrics, file:PATH[:SCALE], none)" % spec)


def temperatures():
    """{thermal zone type: degC} for every readable thermal zone."""
    out = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            name = _read(os.path.join(z, "type"))
            out[name if name not in out else "%s.%s" % (name, os.path.basename(z))] = \
                float(_read(os.path.join(z, "temp"))) / 1000.0
        except Exception:
            # Best effort: some zones (e.g. on Jetson) fail to read mid-call with
            # driver-specific errors; a missing temperature must not end a run.
            pass
    return out


class Sampler(object):
    """Samples a backend at a fixed rate in a background thread."""

    def __init__(self, be, rate_hz=50.0):
        self.be, self.period = be, 1.0 / rate_hz
        self.samples = []  # (t [s], total W, {rail: W})
        self.error = None  # the exception that stopped sampling early, if any
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.samples, self.error, self._stop = [], None, threading.Event()
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self

    def _loop(self):
        t_next = time.perf_counter()
        while not self._stop.is_set():
            try:
                total, rails = self.be.read()
            except Exception as e:  # kept for the caller: a thread's exception is not raised by join()
                self.error = e
                return
            if total is not None:
                self.samples.append((time.perf_counter(), total, rails))
            t_next += self.period
            self._stop.wait(max(0.0, t_next - time.perf_counter()))

    def window(self, t0, t1):
        """The total power [W] of each sample taken between t0 and t1 (perf_counter)."""
        return [w for t, w, _ in self.samples if t0 <= t <= t1]

    def summary(self, trace_points=200):
        if not self.samples:
            return None
        ws = [s[1] for s in self.samples]
        rails = {}
        for _, _, r in self.samples:
            for k, v in r.items():
                rails.setdefault(k, []).append(v)
        step = max(1, len(self.samples) // trace_points)
        t0 = self.samples[0][0]
        return {
            "backend": self.be.name, "total_rail": self.be.total_rail,
            "n": len(ws), "mean_w": sum(ws) / len(ws), "max_w": max(ws), "min_w": min(ws),
            "rails_mean_w": {k: sum(v) / len(v) for k, v in rails.items()},
            "trace": [[round(t - t0, 3), round(w, 3)] for t, w, _ in self.samples[::step]],
        }


def measure_idle(be, seconds, rate_hz=50.0):
    """Mean power over an idle window, or None without a backend.

    Raises RuntimeError if sampling fails: a partial window's mean is not the idle power.
    """
    if be.name == "none" or seconds <= 0:
        return None
    s = Sampler(be, rate_hz).start()
    time.sleep(seconds)
    s.stop()
    if s.error is not None:
        raise RuntimeError("idle sampling failed: %s" % s.error)
    return s.summary(trace_points=20)
