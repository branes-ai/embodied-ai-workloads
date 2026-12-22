"""The XUE inputs a run records: the GPU's busy time over the window (power/busy.py),
and run.py putting it in place of the runner's CPU utilization on a device space."""

import json
import sys
import threading
import time

import pytest

import busy
import power
import run

CPU_UTILIZATION = {"operator": "fma", "work_per_update": 2.0 * 512 ** 3, "server": "cpu",
                   "server_units": 8, "window_s": 10.0, "busy_s": 9.9, "utilization": 9.9 / 80,
                   "source": "process_cpu_time"}


def _result(space):
    return {"conditions": {"memory_space": space}, "notes": "timed 10 updates in 10 s",
            "utilization": dict(CPU_UTILIZATION)}


DEVICE_LINE = {"work": CPU_UTILIZATION["work_per_update"], "cpu_s": 9.9, "cores": 8}


def _fdinfo(root, pid, fd, text):
    d = root / str(pid) / "fdinfo"
    d.mkdir(parents=True, exist_ok=True)
    (d / str(fd)).write_text(text)


def test_drm_engine_time_sums_the_processs_drm_files(tmp_path):
    _fdinfo(tmp_path, 42, 0, "pos:\t0\nflags:\t02\n")                      # not a DRM file
    _fdinfo(tmp_path, 42, 9, "drm-driver:\tmsm\ndrm-engine-gpu:\t3585982547 ns\n"
                             "drm-cycles-gpu:\t3144906267\n")
    _fdinfo(tmp_path, 42, 11, "drm-driver:\tamdgpu\ndrm-engine-gfx:\t10 ns\n"
                              "drm-engine-compute:\t5 ns\n")
    assert busy.drm_engine_ns(42, str(tmp_path)) == {"gpu": 3585982547, "gfx": 10, "compute": 5}
    assert busy.drm_engine_ns(7, str(tmp_path)) is None                     # no such process
    _fdinfo(tmp_path, 43, 9, "drm-driver:\tnouveau\ndrm-client-id:\t3\n")   # no engine time
    assert busy.drm_engine_ns(43, str(tmp_path)) is None


def test_fdinfo_busy_is_the_engine_time_between_the_marks(tmp_path):
    g = busy.GpuBusy(proc_root=str(tmp_path), kgsl=str(tmp_path / "none"), tegra=())
    assert g.source == "drm_fdinfo"
    g.started(42)
    _fdinfo(tmp_path, 42, 9, "drm-driver:\tmsm\ndrm-engine-gpu:\t1000000000 ns\n")
    g.mark("begin", 1.0)
    _fdinfo(tmp_path, 42, 9, "drm-driver:\tmsm\ndrm-engine-gpu:\t10500000000 ns\n")
    g.mark("end", 11.0)
    assert g.busy(10.0) == (pytest.approx(9.5), "drm_fdinfo")


def test_drm_engine_time_counts_a_shared_client_once(tmp_path):
    # Two descriptors of one client (dup or fork) report the same counter.
    one = "drm-driver:\tmsm\ndrm-pdev:\t0000:00:00.0\ndrm-client-id:\t7\ndrm-engine-gpu:\t400 ns\n"
    _fdinfo(tmp_path, 42, 9, one)
    _fdinfo(tmp_path, 42, 10, one)
    _fdinfo(tmp_path, 42, 11, one.replace("client-id:\t7", "client-id:\t8").replace("400", "50"))
    assert busy.drm_engine_ns(42, str(tmp_path)) == {"gpu": 450}


def test_a_drm_counter_that_steps_back_gives_no_reading(tmp_path):
    g = busy.GpuBusy(proc_root=str(tmp_path), kgsl=str(tmp_path / "none"), tegra=())
    g.started(42)
    _fdinfo(tmp_path, 42, 9, "drm-driver:\tmsm\ndrm-engine-gpu:\t1000000000 ns\n")
    g.mark("begin", 1.0)
    _fdinfo(tmp_path, 42, 9, "drm-driver:\tmsm\ndrm-engine-gpu:\t900000000 ns\n")
    g.mark("end", 11.0)
    assert g.busy(10.0) is None


def test_kgsl_counters_are_a_window_ratio_sampled_and_averaged(tmp_path):
    kgsl = tmp_path / "gpubusy"
    kgsl.write_text(" 756132 1018182\n")
    assert busy.kgsl_fraction(str(kgsl)) == pytest.approx(756132 / 1018182)
    kgsl.write_text(" 0 0\n")
    assert busy.kgsl_fraction(str(kgsl)) == 0.0     # idle and clock-gated: 0% busy
    kgsl.write_text(" 900000 1000000\n")
    g = busy.GpuBusy(proc_root=str(tmp_path), kgsl=str(kgsl), tegra=())
    try:
        assert g.source == "kgsl_gpubusy"
        g.mark("begin", time.perf_counter())
        time.sleep(0.5)
        g.mark("end", time.perf_counter())
    finally:
        g.stop()
    assert g.busy(2.0) == (pytest.approx(1.8), "kgsl_gpubusy")


def test_tegra_load_is_per_mille_and_wins_over_fdinfo(tmp_path):
    load = tmp_path / "load"
    load.write_text("250\n")
    g = busy.GpuBusy(proc_root=str(tmp_path), kgsl=str(tmp_path / "none"), tegra=(str(load),))
    try:
        assert g.source == "tegra_gpu_load"
        g.mark("begin", time.perf_counter())
        time.sleep(0.3)
        g.mark("end", time.perf_counter())
    finally:
        g.stop()
    assert g.busy(4.0) == (pytest.approx(1.0), "tegra_gpu_load")


def test_no_window_no_reading(tmp_path):
    g = busy.GpuBusy(proc_root=str(tmp_path), kgsl=str(tmp_path / "none"), tegra=())
    assert g.busy(10.0) is None               # the marks never came
    g.mark("begin", 1.0)
    g.mark("end", 2.0)
    assert g.busy(10.0) is None               # no process told: no fdinfo read


def test_a_device_run_reports_the_gpu_as_its_server():
    class Gpu(object):
        def busy(self, window_s):
            return 0.95 * window_s, "drm_fdinfo"
    r = _result("device")
    r["utilization"] = None                   # the runner leaves a device run's out
    run.add_gpu_utilization(r, Gpu(), 10.0, DEVICE_LINE)
    u = r["utilization"]
    assert (u["server"], u["server_units"], u["source"]) == ("gpu", 1, "drm_fdinfo")
    assert u["utilization"] == pytest.approx(0.95) and u["busy_s"] == pytest.approx(9.5)
    assert u["work_per_update"] == CPU_UTILIZATION["work_per_update"]
    assert "host CPU time 9.900 s over 8 cores" in r["notes"]


def test_a_device_run_without_a_gpu_reading_drops_the_cpus():
    r = _result("shared")
    run.add_gpu_utilization(r, None, 10.0, DEVICE_LINE)
    assert r["utilization"] is None           # never the CPU's against a GPU's peak
    assert "host CPU time" in r["notes"]
    r = _result("device")                     # a CPU block, as an old runner wrote it
    run.add_gpu_utilization(r, None, 10.0, None)
    assert r["utilization"] is None


GPU_TIMESTAMPS = {"operator": "fma", "work_per_update": 25165824.0, "server": "gpu",
                  "server_units": 1, "window_s": 10.0, "busy_s": 6.0, "utilization": 0.6,
                  "source": "gpu_timestamps",
                  "busy_by_kernel": {"sgemm_staged": 5.0, "srownorm": 0.5, "sepilogue": 0.5}}


def test_a_workloads_own_gpu_timestamps_are_kept_and_the_driver_goes_to_the_notes():
    # The workload timed its own dispatches (Vulkan, #7): its utilization stays, and
    # the driver's device-wide reading, which covers more than them, is a note.
    class Gpu:
        def busy(self, window_s):
            return 0.95 * window_s, "kgsl_gpubusy"
    r = _result("shared")
    r["utilization"] = dict(GPU_TIMESTAMPS)
    run.add_gpu_utilization(r, Gpu(), 10.0, DEVICE_LINE)
    assert r["utilization"] == GPU_TIMESTAMPS
    assert "the driver's GPU busy time 9.500 s (kgsl_gpubusy)" in r["notes"]
    assert "host CPU time 9.900 s over 8 cores" in r["notes"]
    # Without a driver reading, or a device line, it stays too.
    r = _result("shared")
    r["utilization"] = dict(GPU_TIMESTAMPS)
    run.add_gpu_utilization(r, None, 10.0, None)
    assert r["utilization"] == GPU_TIMESTAMPS and "driver" not in r["notes"]


def test_only_gpu_timestamps_survive_a_device_run():
    # Any other utilization on a device run is the CPU's, and is dropped as before.
    r = _result("device")
    run.add_gpu_utilization(r, None, 10.0, DEVICE_LINE)
    assert r["utilization"] is None
    # So is another GPU source: power/run.py builds those from the driver itself.
    r = _result("device")
    r["utilization"] = dict(GPU_TIMESTAMPS, source="drm_fdinfo")
    del r["utilization"]["busy_by_kernel"]
    run.add_gpu_utilization(r, None, 10.0, DEVICE_LINE)
    assert r["utilization"] is None


def test_run_workload_reads_the_device_line(tmp_path):
    script = tmp_path / "w.py"
    script.write_text(
        "import sys\n"
        "print('eaw: timed begin', file=sys.stderr, flush=True)\n"
        "print('eaw: timed end 1.5', file=sys.stderr, flush=True)\n"
        "print('eaw: device work 268435456 cpu_s 0.354 cores 8', file=sys.stderr, flush=True)\n"
        "print('{}')\n")
    device = {}
    run.run_workload([sys.executable, str(script)], None, device)
    assert device == {"work": 268435456.0, "cpu_s": 0.354, "cores": 8}


def test_a_host_run_keeps_the_cpu_utilization():
    r = _result("host")
    run.add_gpu_utilization(r, None, 10.0)
    assert r["utilization"] == CPU_UTILIZATION


POWERMETRICS_GPU = """*** Sampled system activity ***
CPU Power: 1200 mW
GPU Power: 300 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 1500 mW
**** GPU usage ****

GPU HW active frequency: 1398 MHz
GPU HW active residency:  97.50% (444 MHz:   0% 1398 MHz:  97%)
"""


def test_powermetrics_reads_the_gpus_active_residency(tmp_path):
    script = tmp_path / "pm.py"
    script.write_text("import sys, time\ntext = %r\nfor _ in range(3):\n"
                      "    sys.stdout.write(text); sys.stdout.flush(); time.sleep(0.02)\n"
                      "time.sleep(30)\n" % POWERMETRICS_GPU)
    t0 = time.perf_counter()
    be = power.PowermetricsBackend(cmd=[sys.executable, str(script)])
    try:
        deadline = time.monotonic() + 5
        while len(be._gpu_active) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be.gpu_residency(t0, time.perf_counter()) == pytest.approx(0.975)
        assert be.gpu_residency(0.0, t0) is None
        g = busy.GpuBusy(be)
        assert g.source == "powermetrics"
        g.mark("begin", t0)
        g.mark("end", time.perf_counter())
        assert g.busy(2.0) == (pytest.approx(1.95), "powermetrics")
    finally:
        be.close()


def test_a_sampler_that_stopped_part_way_gives_no_reading():
    every_100ms = [(t / 10, 0.9) for t in range(0, 101)]          # 0 .. 10 s
    assert busy.covered_mean(every_100ms, 0.0, 10.0, 0.1) == pytest.approx(0.9)
    stopped = [(t, v) for t, v in every_100ms if t <= 4.0]       # nothing after 4 s
    assert busy.covered_mean(stopped, 0.0, 10.0, 0.1) is None
    late = [(t, v) for t, v in every_100ms if t >= 3.0]          # nothing before 3 s
    assert busy.covered_mean(late, 0.0, 10.0, 0.1) is None
    assert busy.covered_mean([], 0.0, 10.0, 0.1) is None


def test_powermetrics_residency_needs_the_whole_window():
    pm = power.PowermetricsBackend.__new__(power.PowermetricsBackend)
    pm._lock = threading.Lock()
    pm._gpu_active = [(t / 10, 0.5) for t in range(0, 41)]       # stopped at 4 s
    assert pm.gpu_residency(0.0, 10.0) is None
    assert pm.gpu_residency(0.0, 4.0) == pytest.approx(0.5)


def test_concurrent_engines_are_not_added_and_capacity_divides():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _fdinfo(root, 42, 9, "drm-driver:\tamdgpu\ndrm-client-id:\t1\n"
                         "drm-engine-gfx:\t800 ns\ndrm-engine-compute:\t600 ns\n")
    assert busy.drm_engine_ns(42, str(root)) == {"gfx": 800, "compute": 600}
    assert busy.engine_busy_ns({"gfx": 0, "compute": 0}, {"gfx": 800, "compute": 600}) == 800
    _fdinfo(root, 43, 9, "drm-driver:\ti915\ndrm-client-id:\t1\n"
                         "drm-engine-video:\t1000 ns\ndrm-engine-capacity-video:\t2\n")
    assert busy.drm_engine_ns(43, str(root)) == {"video": 500}    # two instances


def test_engine_deltas_are_taken_engine_by_engine():
    # The maxima at the marks are both 100, from different engines: the window's
    # busy time is the second engine's 10, not 0.
    assert busy.engine_busy_ns({"a": 100, "b": 0}, {"a": 100, "b": 10}) == 10
    assert busy.engine_busy_ns({"a": 5}, {"a": 5, "b": 7}) == 7      # new engine: from 0
    assert busy.engine_busy_ns({"a": 5, "b": 1}, {"a": 9}) is None   # b's client closed
    assert busy.engine_busy_ns({"a": 5}, {"a": 4}) is None           # stepped back
    assert busy.engine_busy_ns(None, {"a": 4}) is None


def test_a_sampler_that_stalled_inside_the_window_gives_no_reading():
    ends_only = [(0.1, 0.0), (9.9, 0.0)]
    assert busy.covered_mean(ends_only, 0.0, 10.0, 0.2) is None


def test_the_workload_waits_for_each_snapshot(tmp_path):
    # The child goes on past a marker only after the parent has taken its snapshot:
    # it checks that the snapshot's file exists once its stdin line arrives.
    snaps = tmp_path / "snaps"
    script = tmp_path / "w.py"
    script.write_text(
        "import os, sys\n"
        "assert os.environ.get('EAW_SYNC') == '1'\n"
        "seen = []\n"
        "for which in ('begin', 'end'):\n"
        "    print('eaw: timed ' + which + (' 1.0' if which == 'end' else ''), file=sys.stderr, flush=True)\n"
        "    sys.stdin.readline()\n"
        "    seen.append(os.path.exists(os.path.join(%r, which)))\n"
        "print('{\"seen\": %%s}' %% str(seen).lower())\n" % str(snaps))
    snaps.mkdir()

    class Gpu(object):
        def started(self, pid):
            pass

        def mark(self, which, t):
            (snaps / which).write_text("x")

    out, _, _, _ = run.run_workload([sys.executable, str(script)], Gpu())
    assert json.loads(out) == {"seen": [True, True]}


def test_a_device_line_without_a_core_count_still_counts():
    class Gpu(object):
        def busy(self, window_s):
            return 0.5 * window_s, "drm_fdinfo"
    r = _result("device")
    run.add_gpu_utilization(r, Gpu(), 10.0, dict(DEVICE_LINE, cores=0))
    assert r["utilization"]["utilization"] == pytest.approx(0.5)
    assert "host CPU time 9.900 s" in r["notes"] and "0 cores" not in r["notes"]


def test_an_idle_kgsl_gpu_reads_zero_and_keeps_the_window_covered(tmp_path):
    # The EVK's file reads "0 0" while the GPU is idle: a run that leaves the GPU
    # idle for stretches still has a reading, as the mean of busy and idle windows.
    kgsl = tmp_path / "gpubusy"
    samples = []
    for i in range(50):                                   # 0 .. 9.8 s, every 0.2 s
        kgsl.write_text(" 0 0\n" if (i // 5) % 2 else " 800000 1000000\n")
        samples.append((i * 0.2, busy.kgsl_fraction(str(kgsl))))
    assert busy.covered_mean(samples, 0.0, 10.0, 0.2) == pytest.approx(0.4)
