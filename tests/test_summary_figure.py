"""The summary figure at the top of each class's summary page (issue #72)."""

import copy
import json
import types

import pytest

import results_page
import run
import summary_figure as sf

RESULT = {
    "id": "", "model_id": "", "hardware_id": "", "variant": "f32",
    "conditions": {"batch_size": 1, "warmup_iterations": 10, "test_iterations": 100,
                   "backend": "cpu", "memory_space": "host", "parameters": {}},
    "latency": {},
    "precision": {"number_format": "f32", "reference_format": "f64", "max_rel_error": 1e-7},
    "timestamp": "",
}


def _run(workload, size_key, size, p99, machine="intel_core_i7_12700k", fmt="f32",
         energy=None, extra=None, stamp="2026-12-18T12:00:00Z"):
    r = copy.deepcopy(RESULT)
    params = dict({size_key: size}, **(extra or {}))
    r.update(model_id=workload, hardware_id=machine, variant=fmt, timestamp=stamp,
             id="%s/%s/cpu/host/%s/%s=%s/%s" % (workload, machine, fmt, size_key, size, stamp))
    r["conditions"]["parameters"] = params
    r["precision"]["number_format"] = fmt
    r["latency"] = {"mean_ms": p99 * 0.9, "p50_ms": p99 * 0.9, "p99_ms": p99, "max_ms": p99 * 1.1}
    if energy is not None:
        r["power"] = {"mean_watts": 10.0, "idle_watts": 4.0, "idle_subtracted": True,
                      "energy_per_inference_mj": energy}
    return r


def _load(tmp_path, runs):
    for i, (machine, r) in enumerate(runs):
        d = tmp_path / machine / "2026-12-18"
        d.mkdir(parents=True, exist_ok=True)
        (d / ("%d_" % i + run.safe_name(r))).write_text(json.dumps(r))
    return results_page.load(str(tmp_path))


def _pipeline(**stages):
    """A stand-in for the schemas' PipelineEntry: {key: (rate_hz, share, parameters)}."""
    by = {k: types.SimpleNamespace(rate_hz=v[0], share=v[1], parameters=v[2])
          for k, v in stages.items()}
    return types.SimpleNamespace(stage=lambda k: by[k])


def _sized(runs):
    return {s: {"latency": {"p99_ms": p}} for s, p in runs.items()}


def test_held_is_the_largest_size_with_every_smaller_one_held():
    assert sf.held(_sized({10: 0.5, 20: 0.9, 50: 1.2, 100: 0.8}), 1.0) == 20   # 100 after a miss
    assert sf.held(_sized({10: 0.5, 20: 0.9}), 1.0) == 20
    assert sf.held(_sized({10: 1.5, 20: 0.9}), 1.0) is None


def test_the_pipelines_share_comes_first_and_absorbs_an_equal_choice():
    assert sf.choices(0.3) == [(0.3, "30%, the pipeline's share"), (1.0, "100%"), (0.5, "50%"),
                               (0.25, "25%"), (0.1, "10%")]
    assert [s for s, _ in sf.choices(0.1)] == [0.1, 1.0, 0.5, 0.25]


def test_the_budget_is_the_share_of_the_period(tmp_path):
    """At 100 Hz the period is 10 ms: a 10% share holds what runs in 1 ms, all of it 10 ms."""
    p99 = {10: 0.4, 20: 0.8, 50: 3.0, 100: 9.0, 200: 20.0}
    results = _load(tmp_path, [("intel_core_i7_12700k",
                                _run("mpc", "horizon", n, t, extra={"method": "riccati"},
                                     energy=0.5)) for n, t in p99.items()])
    by_share = {s: sf.stage_points("mpc", results, results_page, 100, s) for s in (0.1, 1.0)}
    assert [p["size"] for p in by_share[0.1]] == [20]
    assert [p["size"] for p in by_share[1.0]] == [100]
    assert by_share[1.0][0]["w"] == pytest.approx(0.05)   # 0.5 mJ x 100 Hz
    assert not by_share[1.0][0]["top"]   # 200 ran and missed: the budget limited it


def test_a_spot_check_and_a_half_format_are_not_points(tmp_path):
    runs = [_run("mpc", "horizon", n, 0.1, extra={"method": "riccati"}) for n in (10, 20)]
    runs += [_run("mpc", "horizon", n, 0.1, fmt="f16", extra={"method": "riccati"})
             for n in (10, 20, 50)]
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    assert sf.stage_points("mpc", results, results_page, 100, 1.0) == []


def test_a_machine_without_power_gets_its_stand_in(tmp_path):
    runs = [_run("mpc", "horizon", n, 0.1, machine="qualcomm_iq8275_evk",
                 extra={"method": "riccati"}) for n in (10, 20, 50)]
    results = _load(tmp_path, [("qualcomm_iq8275_evk", r) for r in runs])
    (p,) = sf.stage_points("mpc", results, results_page, 100, 1.0)
    assert (p["w"], p["standin"], p["top"]) == (16.0, True, True)


def test_the_front_is_per_machine_and_viable_only():
    pts = [{"machine": "a", "size": 100, "w": 1.0}, {"machine": "a", "size": 50, "w": 2.0},
           {"machine": "a", "size": 10, "w": 0.1}, {"machine": "b", "size": 50, "w": 5.0}]
    sf.front(pts, viable=20)
    assert [p["front"] for p in pts] == [True, False, False, True]


def test_the_demand_lines_rise_as_the_share_falls(tmp_path):
    runs = [_run("gemm", "n", n, 1.0, energy=1.0) for n in (128, 512, 2048)]
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    html = sf.gemm_figure(results, results_page, _pipeline(detect=(None, 0.3, None)))
    resnet = 2 * 4.09 * 60
    assert "%.3g ms of each" % (0.3 * 1000 / 60) in html
    assert html.count("ResNet-50") == 5   # one line per budget
    assert sf._range([resnet / 0.1])[1] == 10000


def test_the_figure_opens_the_summary_before_the_xue_section(tmp_path):
    runs = [_run("eskf", "landmarks", k, 0.01 * k, energy=0.1) for k in (8, 32, 64, 128)]
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    cls = next(c for c in results_page.classes(results) if c["name"] == "eskf")
    pipe = _pipeline(imu=(200, 0.05, {"landmarks": 32}))
    fig = results_page._summary_figure(cls, results, pipe)
    assert fig.startswith("<style>") and fig.count('class="eaw-figure eaw-share"') == 1
    block = next(line for line in fig.splitlines() if line.startswith('<div class="eaw-figure'))
    assert block.count(" checked") == 1 and block.count('type="radio"') == 5
    # 5% of 5 ms is 0.25 ms: 8 landmarks (0.08 ms) hold, 32 (0.32 ms) do not.
    assert "Budget 0.25 ms of 5 ms" in block
    page = results_page.render_summary(cls, results)
    about = page.index(cls["about"][:40])
    assert about < page.index('<div class="eaw-figure') < page.index("## Throughput, utilization")
