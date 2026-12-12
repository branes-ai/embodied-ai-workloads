"""power/run.py and scripts/results_page.py, without a workload binary."""

import copy
import json
import os

import pytest

import power
import results_page
import run

RESULT = {
    "id": "gemm/intel_core_i7_12700k/cpu/host/f64/n=128/2026-12-12T18:00:00Z",
    "model_id": "gemm",
    "hardware_id": "intel_core_i7_12700k",
    "variant": "f64",
    "conditions": {
        "batch_size": 1,
        "warmup_iterations": 100,
        "test_iterations": 1000,
        "backend": "cpu",
        "memory_space": "host",
        "parameters": {"n": 128},
    },
    "latency": {"mean_ms": 0.35, "p50_ms": 0.35, "p99_ms": 0.38, "max_ms": 0.43},
    "precision": {"number_format": "f64", "reference_format": "f80", "max_rel_error": 4.4e-16},
    "timestamp": "2026-12-12T18:00:00Z",
}


class FakeBackend(power.Backend):
    name, total_rail, source, scope = "jetson", "VDD_IN", "ina3221", "module"


def test_energy_per_update_subtracts_idle():
    # 2 W above idle for 10 s over 1000 updates is 20 mJ an update.
    assert run.energy_per_update_mj(6.0, 4.0, 10.0, 1000) == pytest.approx(20.0)
    assert run.energy_per_update_mj(6.0, None, 10.0, 1000) == pytest.approx(60.0)
    assert run.energy_per_update_mj(6.0, 4.0, 10.0, 0) is None


def test_add_power_fills_the_schema_fields():
    r = copy.deepcopy(RESULT)
    note = run.add_power(r, FakeBackend(), [6.0] * 20, {"mean_w": 4.0}, 10.0)
    p = r["power"]
    assert p["mean_watts"] == 6.0 and p["idle_watts"] == 4.0 and p["idle_subtracted"]
    assert p["energy_per_inference_mj"] == pytest.approx(20.0)
    assert (p["source"], p["scope"], p["rail"]) == ("ina3221", "module", None)
    assert "20 samples" in note
    run.validate(r)


def test_add_power_refuses_a_short_window():
    r = copy.deepcopy(RESULT)
    note = run.add_power(r, FakeBackend(), [6.0] * 3, None, 0.05)
    assert "power" not in r
    assert "--duration" in note


def test_sampler_window_selects_by_time():
    s = power.Sampler(power.Backend())
    s.samples = [(t, float(t), {}) for t in range(10)]
    assert s.window(2.5, 5.0) == [3.0, 4.0, 5.0]


def test_safe_name():
    assert run.safe_name(RESULT) == "gemm_cpu_host_f64_n128_20261212T180000Z.json"


def _write(tmp_path, machine, session, result):
    d = tmp_path / machine / session
    d.mkdir(parents=True, exist_ok=True)
    (d / run.safe_name(result)).write_text(json.dumps(result))


def test_page_from_results(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-12", RESULT)
    results = results_page.load(str(tmp_path))
    text = results_page.render(results)
    assert "## gemm" in text and "**n = 128**" in text
    assert "| intel_core_i7_12700k | 2026-12-12 | cpu | host | f64 | 0.35 | 0.38 | 0.43 | – |" in text


def test_page_check_detects_a_stale_page(tmp_path):
    res, page = tmp_path / "results", tmp_path / "page.md"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--page", str(page)]) == 0
    assert results_page.main(["--check", "--results", str(res), "--page", str(page)]) == 0
    other = dict(RESULT, timestamp="2026-12-12T19:00:00Z")
    _write(res, "intel_core_i7_12700k", "s1", other)
    assert results_page.main(["--check", "--results", str(res), "--page", str(page)]) == 1


def test_invalid_result_is_rejected(tmp_path):
    bad = dict(RESULT, conditions=dict(RESULT["conditions"], memory_space="pinned"))
    _write(tmp_path, "intel_core_i7_12700k", "s1", bad)
    with pytest.raises(ValueError, match="not a valid BenchmarkResult"):
        results_page.load(str(tmp_path))


def test_machine_folder_must_match(tmp_path):
    _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", RESULT)
    with pytest.raises(ValueError, match="is not its folder"):
        results_page.load(str(tmp_path))


def test_committed_page_is_up_to_date():
    assert results_page.main(["--check"]) == 0


def test_committed_results_folder_exists():
    assert os.path.isdir(results_page.RESULTS)
