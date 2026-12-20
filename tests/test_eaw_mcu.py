"""The MCU firmware's host side (firmware/eaw_mcu, issue 79): eaw_mcu_run.py's
result from a firmware line, its conversation with the firmware, and the
firmware's subsample of the timed updates."""

import json
import os
import shutil
import socket
import subprocess
import threading

import pytest

import eaw_mcu_run

HERE = os.path.dirname(os.path.abspath(__file__))
FIRMWARE = os.path.join(os.path.dirname(HERE), "firmware", "eaw_mcu")
HZ = 240_000_000


def firmware_line(cycles=(3_600_000, 3_600_240, 3_599_760, 3_600_000), stride=1, updates=None):
    """A run line as bench.cpp's report() writes it: n=64 f32 gemm, 15 ms an update."""
    updates = updates or len(cycles) * stride
    per = sum(cycles) / len(cycles)
    total = int(per * updates)
    return {
        "eaw_mcu": 1, "workload": "gemm", "parameters": {"n": 64}, "format": "f32",
        "warmup": 10, "min_updates": 10, "duration_s": 0.06, "clock_hz": HZ,
        "compiler": "GNU 14.3.0",
        "precision": {"max_abs_error": 2.4e-6, "max_rel_error": 1.4e-7,
                      "reference_format": "double-double",
                      "norm": "elementwise, relative to sum_k |a_ik b_kj|"},
        "updates": updates, "wall_s": total / HZ * 1.0001, "total": total,
        "sum_sq": float(sum(c * c for c in cycles) * stride), "min": min(cycles),
        "max": max(cycles), "stride": stride, "cycles": list(cycles),
    }


def args(**kw):
    a = dict(machine="arduino_ventuno_q_mcu", workload="gemm", format="f32", n=64)
    a.update(kw)
    return type("Args", (), a)


INFO = {"mtl5": "f" * 40, "core": "1.1.0", "flags": "arduino:zephyr 1.1.0, -std=gnu++20"}


def test_result_is_a_valid_benchmark_result():
    from embodied_schemas import BenchmarkResult

    r = eaw_mcu_run.result(args(), firmware_line(), INFO, "eaw_mcu_run.py --n 64")
    BenchmarkResult.model_validate(r)
    assert r["id"].startswith("gemm/arduino_ventuno_q_mcu/cpu/host/f32/n=64/")
    assert r["conditions"]["input_shape"] == [64, 64]
    assert r["conditions"]["test_iterations"] == 4
    assert r["reproducibility"]["dependencies"]["mtl5"] == "f" * 40
    # The MCU's own conditions, which power/run.py keeps.
    assert r["conditions"]["os_version"] == "Zephyr, Arduino zephyr core 1.1.0"
    assert r["conditions"]["cpu_governor"] is None and r["conditions"]["clocks"] is None


def test_latency_from_cycles():
    lat = eaw_mcu_run.latency(firmware_line())
    assert lat["mean_ms"] == pytest.approx(15.0)
    assert lat["min_ms"] == pytest.approx(3_599_760 / HZ * 1e3)
    assert lat["max_ms"] == pytest.approx(3_600_240 / HZ * 1e3)
    assert lat["p50_ms"] == pytest.approx(15.0)   # the middle two are 3.6e6
    # The sample std of the four cycle counts (numpy's ddof=1), in ms.
    assert lat["std_ms"] == pytest.approx((2 * 240 ** 2 / 3) ** 0.5 / HZ * 1e3)


def test_utilization_counts_the_cycles_inside_the_updates():
    run = firmware_line()
    u = eaw_mcu_run.utilization(run, 2.0 * 64 ** 3)
    assert u["server"] == "cpu" and u["server_units"] == 1 and u["source"] == "counters"
    assert u["utilization"] == pytest.approx(1 / 1.0001)


def test_a_subsampled_run_says_so():
    r = eaw_mcu_run.result(args(), firmware_line(stride=4), INFO, "x")
    assert r["conditions"]["test_iterations"] == 16
    assert "every 4-th update (4 of 16)" in r["notes"]


def test_eskf_work_is_the_hosts_flops_per_update():
    # workloads/eskf/eskf.hpp: 27000 + 1380 m + 60 m^2 + m^3 / 3 for m rows.
    work = eaw_mcu_run.WORKLOADS["eskf"]["work"]
    for k in (1, 8, 32):
        m = 3 * k
        assert work(k) == pytest.approx(27000 + 1380 * m + 60 * m * m + m ** 3 / 3)


def test_an_f64_eskf_has_no_precision():
    from embodied_schemas import BenchmarkResult

    line = firmware_line()
    line.update(workload="eskf", parameters={"landmarks": 8}, format="f64")
    line["precision"] = {"max_abs_error": 0.0, "max_rel_error": 0.0, "reference_format": "",
                         "norm": "the MCU has no format wider than f64 for a reference"}
    r = eaw_mcu_run.result(args(workload="eskf", format="f64"), line, INFO, "x")
    BenchmarkResult.model_validate(r)
    assert r["precision"] is None and "no format wider than f64" in r["notes"]
    assert r["conditions"]["input_shape"] == [15, 24]


def test_mpc_work_is_the_hosts_flops_per_step():
    # mpc.hpp's static_asserts at N = 1.
    assert eaw_mcu_run.mpc_work(1, "condensed") == pytest.approx(2.0 * 16 * 12 + 64.0 / 3 + 2.0 * 4 * 12 + 2.0 * 16)
    assert eaw_mcu_run.mpc_work(1, "riccati") == pytest.approx(
        2.0 * 4 * 144 + 2.0 * 16 * 12 + 2.0 * 4 * 144 + 64.0 / 3 + 2.0 * 12 * 16 + 2.0 * 4 * 12)


def test_mpc_command_carries_the_method(tmp_path, monkeypatch):
    line = firmware_line()
    line.update(workload="mpc", parameters={"horizon": 10, "method": "riccati"})
    fw = FakeFirmware(line)
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    out = tmp_path / "r.json"
    eaw_mcu_run.main(["--workload", "mpc", "--format", "f32", "--horizon", "10", "--method", "riccati",
                      "--build-info", str(info), "--out", str(out)])
    assert fw.commands[-1] == "run mpc f32 10 10 10 0.000 riccati"
    r = json.loads(out.read_text())
    assert r["conditions"]["input_shape"] == [40, 120]
    assert r["utilization"]["work_per_update"] == pytest.approx(eaw_mcu_run.mpc_work(10, "riccati"))


def test_mtt_takes_its_work_from_the_firmware(tmp_path, monkeypatch):
    line = firmware_line()
    line.update(workload="mtt", parameters={"targets": 32, "batch": "stacked"}, work=123456.5)
    fw = FakeFirmware(line)
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    out = tmp_path / "r.json"
    eaw_mcu_run.main(["--workload", "mtt", "--format", "f32", "--targets", "32", "--batch", "stacked",
                      "--build-info", str(info), "--out", str(out)])
    assert fw.commands[-1] == "run mtt f32 32 10 10 0.000 stacked"
    r = json.loads(out.read_text())
    assert r["conditions"]["input_shape"] == [192, 29 + 8]   # mtt.hpp's detections(32)
    assert r["utilization"]["work_per_update"] == 123456.5


def test_msckf_command_carries_the_elimination_and_the_window(tmp_path, monkeypatch):
    line = firmware_line()
    line.update(workload="msckf", parameters={"features": 100, "window": 10, "eliminate": "qr"},
                work=6.5e6)
    fw = FakeFirmware(line)
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    out = tmp_path / "r.json"
    eaw_mcu_run.main(["--workload", "msckf", "--format", "f32", "--features", "100",
                      "--build-info", str(info), "--out", str(out)])
    assert fw.commands[-1] == "run msckf f32 100 10 10 0.000 qr 10"   # the window's default, 10
    r = json.loads(out.read_text())
    assert r["conditions"]["input_shape"] == [75, 2000]   # eaw-msckf's [15 + 6W, 2WL]
    assert r["conditions"]["parameters"] == {"features": 100, "window": 10, "eliminate": "qr"}
    assert r["utilization"]["work_per_update"] == 6.5e6
    line.update(parameters={"features": 25, "window": 5, "eliminate": "schur"})
    fw = FakeFirmware(line)   # one connection each
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    eaw_mcu_run.main(["--workload", "msckf", "--format", "f64", "--features", "25", "--window", "5",
                      "--eliminate", "schur", "--build-info", str(info), "--out", str(out)])
    assert fw.commands[-1] == "run msckf f64 25 10 10 0.000 schur 5"
    assert json.loads(out.read_text())["conditions"]["input_shape"] == [45, 250]
    with pytest.raises(SystemExit):
        eaw_mcu_run.main(["--workload", "msckf", "--format", "f32", "--features", "25", "--window", "1",
                          "--build-info", str(info), "--out", str(out)])


def test_a_broken_run_line_fails_with_its_text(tmp_path, monkeypatch):
    fw = FakeFirmware('{"eaw_mcu": 1, "norm": "cut')
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    with pytest.raises(SystemExit, match="not JSON"):
        eaw_mcu_run.main(["--workload", "gemm", "--format", "f32", "--n", "8", "--build-info", str(info)])


@pytest.mark.parametrize("bad", [["--warmup", "-1"], ["--updates", "0"], ["--duration", "-2"]])
def test_schedule_values_are_checked(bad):
    with pytest.raises(SystemExit):
        eaw_mcu_run.main(["--workload", "gemm", "--format", "f32", "--n", "8"] + bad)


class FakeFirmware(object):
    """The firmware's side of the monitor: answers hello, then one run command
    with its markers and run line."""

    def __init__(self, line):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.address = self.srv.getsockname()
        self.line, self.commands = line, []
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        conn, _ = self.srv.accept()
        f = conn.makefile("rwb")
        for raw in f:
            cmd = raw.decode().strip()
            self.commands.append(cmd)
            if cmd == "hello":
                f.write(b"eaw_mcu ready clock_hz=240000000\n")
            elif cmd.startswith("run "):
                f.write(b"eaw_mcu timed begin\n")
                f.write(b"eaw_mcu working precision step 100 of 2000\n")
                f.write(b"eaw_mcu working\n")
                f.write(b"eaw_mcu timed end 0.060006\n")
                text = self.line if isinstance(self.line, str) else json.dumps(self.line)
                f.write((text + "\n").encode())
            f.flush()
        conn.close()


def test_main_relays_the_markers_and_writes_the_result(tmp_path, monkeypatch, capsys):
    fw = FakeFirmware(firmware_line())
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    monkeypatch.delenv("EAW_SYNC", raising=False)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    out = tmp_path / "r.json"
    assert eaw_mcu_run.main(["--workload", "gemm", "--format", "f32", "--n", "64",
                             "--updates", "4", "--build-info", str(info), "--out", str(out)]) == 0
    assert fw.commands[-1] == "run gemm f32 64 10 4 0.000"
    err = capsys.readouterr().err
    assert "eaw: timed begin\n" in err and "eaw: timed end 0.060006\n" in err
    assert "working" not in err   # progress lines are not relayed
    assert json.loads(out.read_text())["latency"]["mean_ms"] == pytest.approx(15.0)


def test_a_skipped_size_fails_the_run(tmp_path, monkeypatch):
    line = {"eaw_mcu": 1, "workload": "gemm", "parameters": {"n": 512}, "format": "f32",
            "skipped": "the three matrices do not fit in RAM"}
    fw = FakeFirmware(line)
    monkeypatch.setattr(eaw_mcu_run, "MONITOR", fw.address)
    info = tmp_path / "build_info.json"
    info.write_text(json.dumps(INFO))
    with pytest.raises(SystemExit, match="do not fit in RAM"):
        eaw_mcu_run.main(["--workload", "gemm", "--format", "f32", "--n", "512",
                          "--build-info", str(info)])


DRIVER = r"""
#include "bench.hpp"
#include <cstdio>
int main() {
    static eaw_mcu::samples s;
    s.clear();
    const unsigned long n = 10000;   // past two doublings of the 4096-sample buffer
    for (unsigned long i = 0; i < n; ++i) s.add(static_cast<std::uint32_t>(i));
    for (std::size_t k = 0; k < s.n; ++k)
        if (s.c[k] != k * s.stride) { std::printf("bad %zu %lu\n", k, (unsigned long)s.c[k]); return 1; }
    std::printf("%llu %zu %lu %lu %lu %llu\n", (unsigned long long)s.count, s.n,
                (unsigned long)s.stride, (unsigned long)s.min, (unsigned long)s.max,
                (unsigned long long)s.total);
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_firmware_subsample_is_every_stride_th_update(tmp_path):
    src = tmp_path / "driver.cpp"
    src.write_text(DRIVER)
    exe = tmp_path / "driver"
    subprocess.run(["g++", "-std=c++20", "-I", FIRMWARE, str(src), "-o", str(exe)], check=True)
    count, kept, stride, lo, hi, total = map(int, subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True).stdout.split())
    assert (count, stride, lo, hi) == (10000, 4, 0, 9999)
    assert kept == 2500   # updates 0, 4, ..., 9996
    assert total == 9999 * 10000 // 2


HEARTBEAT = r"""
#define EAW_MCU_HOST_TEST
#include "bench.hpp"
#include <cstdio>
static std::uint64_t now = 0;   // the true cycles; the counter is its low 32 bits
std::uint32_t eaw_mcu::cycles() { return static_cast<std::uint32_t>(now); }
std::uint32_t eaw_mcu::clock_hz() { return 240000000u; }
int main() {
    eaw_mcu::heartbeat beat;
    int first = -1, beats = 0;
    for (int s = 9; s <= 189; s += 9) {   // a poll every 9 s: two of them span a wrap
        now = static_cast<std::uint64_t>(s) * 240000000u;
        if (beat.due()) { ++beats; if (first < 0) first = s; }
    }
    std::printf("%d %d\n", first, beats);
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_firmware_heartbeat_counts_across_the_counter_wrap(tmp_path):
    """Polled every 9 s, the 32-bit counter's difference since the last beat wraps
    before reaching 10 s: the beat must come from the summed deltas, at 18 s, not
    at 189 s (past the host's 120 s silence limit)."""
    src = tmp_path / "heartbeat.cpp"
    src.write_text(HEARTBEAT)
    exe = tmp_path / "heartbeat"
    subprocess.run(["g++", "-std=c++20", "-I", FIRMWARE, str(src), "-o", str(exe)], check=True)
    first, beats = map(int, subprocess.run([str(exe)], check=True, capture_output=True,
                                           text=True).stdout.split())
    assert first == 18 and beats == 10


COMMAND = r"""
#define EAW_MCU_HOST_TEST
#include "workloads.hpp"
#include <cstdarg>
#include <cstdio>
// command.cpp's world: write() prints, and each workload prints what it was asked.
std::uint32_t eaw_mcu::cycles() { return 0; }
std::uint32_t eaw_mcu::clock_hz() { return 240000000u; }
void eaw_mcu::write(const char* s) { std::fputs(s, stdout); }
void eaw_mcu::writef(const char* fmt, ...) { va_list a; va_start(a, fmt); std::vprintf(fmt, a); va_end(a); }
namespace eaw_mcu {
bool gemm(const char*, std::size_t, const schedule&, samples&) { return true; }
bool eskf(const char*, std::size_t, const schedule&, samples&) { return true; }
bool mpc(const char*, std::size_t, const char*, const schedule&, samples&) { return true; }
bool mtt(const char*, std::size_t, const char*, const schedule&, samples&) { return true; }
bool msckf(const char* f, std::size_t L, std::size_t W, const char* e, const schedule&, samples&) {
    std::printf("msckf %s %zu %zu %s\n", f, L, W, e);
    return true;
}
}
int main(int argc, char** argv) {
    static eaw_mcu::samples s;
    for (int i = 1; i < argc; ++i) eaw_mcu::command(argv[i], s);
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_firmware_msckf_command_takes_its_window_or_refuses_one_that_is_not_a_number(tmp_path):
    src = tmp_path / "command_driver.cpp"
    src.write_text(COMMAND)
    exe = tmp_path / "command_driver"
    subprocess.run(["g++", "-std=c++20", "-I", FIRMWARE, str(src),
                    os.path.join(FIRMWARE, "command.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), "run msckf f32 100 2 5 0 qr 5", "run msckf f32 100 2 5 0 qr",
                          "run msckf f32 100 2 5 0 qr nope", "run msckf f32 100 2 5 0 qr 5x",
                          "run msckf f32 100 2 5 0 qr 1"],
                         check=True, capture_output=True, text=True).stdout.splitlines()
    assert out[0] == "msckf f32 100 5 qr"
    assert out[1] == "msckf f32 100 10 qr"   # no window: 10
    assert out[2].startswith("eaw_mcu error unrecognized command: ") and out[2].endswith("qr nope")
    assert out[3].startswith("eaw_mcu error unrecognized command: ") and out[3].endswith("qr 5x")
    assert out[4].startswith("eaw_mcu error out of range: ")
    assert len(out) == 5
