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
    assert html.count("ResNet-50") == 10   # a line and its text per budget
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


def test_the_figure_ranks_only_what_the_pipeline_could_fly(tmp_path):
    """MSCKF schur in f32 can lose positive definiteness: the ISR pipeline does not fly it."""
    runs = [_run("msckf", "features", n, 1.0, extra={"window": 10, "eliminate": e}, energy=1.0)
            for e in ("qr", "schur") for n in (50, 100, 200)]
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    pts = sf.stage_points("msckf", results, results_page, 20, 1.0)
    assert [p["cfg"].rsplit(", ", 1)[1] for p in pts] == ["qr"]
    assert "schur in f64 only" in "\n".join(sf.notes("msckf", _pipeline(vio=(20, 0.15, {})),
                                                     results_page))


def test_a_sweep_never_mixes_power_modes(tmp_path):
    runs = []
    for mode, p99 in (("15W", 0.8), ("25W", 0.2)):
        for n in (10, 20, 50):
            r = _run("mpc", "horizon", n, p99, machine="nvidia_jetson_orin_nano_8gb",
                     extra={"method": "riccati"}, energy=0.1,
                     stamp="2026-12-18T1%d:00:00Z" % (1 if mode == "15W" else 2))
            r["conditions"]["power_mode"] = mode
            runs.append(r)
    results = _load(tmp_path, [("nvidia_jetson_orin_nano_8gb", r) for r in runs])
    pts = sf.stage_points("mpc", results, results_page, 100, 0.5)   # a 5 ms budget
    assert sorted(p["cfg"].rsplit(", ", 1)[1] for p in pts) == ["15W", "25W"]


def test_every_point_the_budget_did_not_limit_has_a_caret():
    pts = [{"machine": "i7-12700K", "cfg": "a", "size": 100, "w": 1.0, "top": True, "p99": 1},
           {"machine": "i7-12700K", "cfg": "b", "size": 100, "w": 2.0, "top": True, "p99": 1}]
    sf.front(pts, viable=10)
    assert [p["front"] for p in pts] == [True, False]
    svg = sf.chart("t", "s", pts, "y", "x", (10, 1000), (0.1, 10))
    assert svg.count('class="capmark"') == 2


def test_configurations_tied_in_both_stay_on_the_front_and_share_a_marker():
    pts = [{"machine": "IQ-8275 EVK", "cfg": c, "size": 512, "w": 16.0, "standin": True,
            "p99": t} for c, t in (("cpu generic", 1.0), ("cpu simd", 2.0))]
    sf.front(pts, viable=32)
    assert [p["front"] for p in pts] == [True, True]
    svg = sf.chart("t", "s", pts, "y", "x", (10, 1000), (1, 100))
    assert svg.count('<g class="pt ') == 1 and "cpu generic: 512" in svg
    assert sf.table(pts, "n", str).count("<tr><td>") == 2


def test_gemm_energy_per_flop_is_the_runs_energy_per_update(tmp_path):
    """Not mean power over a median-latency throughput: 1 mJ per 2n³ FLOP, n = 1000."""
    runs = [_run("gemm", "n", n, 50.0, energy=1.0) for n in (250, 500, 1000)]
    for r in runs:
        r["latency"]["p50_ms"] = 10.0   # a median far from the window's time per update
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    (p,) = sf.gemm_points(results, results_page)
    assert p["w"] == pytest.approx(1e9 / 2e9)   # 0.5 pJ/FLOP


def test_the_buttons_show_only_where_they_can_switch_the_chart():
    assert ".eaw-share .eaw-pick{display:none}" in sf.STYLE
    assert "@supports selector(:has(a)){.eaw-share .eaw-pick{display:flex" in sf.STYLE


def test_the_mpc_text_claims_the_horizon_ratio_not_a_compute_ratio():
    text = sf.STAGES["mpc"]["meaning"]
    assert "25 times its horizon" in text and "25 times the compute" not in text


def test_one_marker_per_place_each_configuration_with_its_own_claims():
    """Configurations at one place share a marker, so no hit area hides another, and its
    tooltip gives each its own power source and caret."""
    base = {"machine": "IQ-8275 EVK", "size": 512, "w": 16.0, "p99": 1.0}
    pts = [dict(base, cfg="a", standin=True, top=True), dict(base, cfg="b", standin=False, top=False)]
    sf.front(pts, viable=32)
    svg = sf.chart("t", "s", pts, "y", "x", (10, 1000), (1, 100))
    assert svg.count('<g class="pt ') == 1 and svg.count('class="hit"') == 1
    tip = svg[svg.rindex("<title>"):]
    assert ("a: 512 (not limited by the budget: the largest size that ran); 16 W, a stand-in" in tip
            and "b: 512; 16 W above idle; best" in tip)
    marker = svg[svg.index('<g class="pt '):svg.index('class="hit"')]
    assert "front" in marker and "standin" not in marker   # one of the two is measured


def test_every_plotted_configuration_is_listed_outside_the_svg():
    pts = [{"machine": "i7-12700K", "cfg": "best", "size": 100, "w": 1.0},
           {"machine": "i7-12700K", "cfg": "worse", "size": 50, "w": 2.0}]
    sf.front(pts)
    html = sf.every_point(pts, "n", str)
    assert html.startswith("<details>") and "(2)" in html and "worse" in html
    assert "worse" not in sf.table(pts, "n", str)


def test_the_network_demand_is_text_as_well_as_lines(tmp_path):
    runs = [_run("gemm", "n", n, 1.0, energy=1.0) for n in (128, 512, 2048)]
    results = _load(tmp_path, [("intel_core_i7_12700k", r) for r in runs])
    html = sf.gemm_figure(results, results_page, _pipeline(detect=(None, 0.3, None)))
    assert "<p>Demand in 5 ms of each frame: MobileNetV2, 120 GFLOP/s; ResNet-50, 1,636 GFLOP/s" in html


def test_points_closer_than_a_hit_area_share_a_marker():
    """2 units apart on screen: their hit circles would overlap, so one marker, both named."""
    pts = [{"machine": "Ventuno Q", "cfg": "cpu generic", "size": 300, "w": 1.30, "p99": 1},
           {"machine": "Ventuno Q", "cfg": "cpu openblas", "size": 300, "w": 1.31, "p99": 1},
           {"machine": "Ventuno Q", "cfg": "cpu simd", "size": 20, "w": 0.05, "p99": 1}]
    sf.front(pts, viable=10)
    svg = sf.chart("t", "s", pts, "y", "x", (10, 1000), (0.01, 100))
    assert svg.count('class="hit"') == 2
    assert "cpu generic: 300" in svg and "cpu openblas: 300" in svg


def test_a_shared_marker_says_which_configurations_are_best():
    pts = [{"machine": "Jetson Orin Nano", "cfg": "generic", "size": 150, "w": 0.0399, "p99": 1},
           {"machine": "Jetson Orin Nano", "cfg": "simd", "size": 148, "w": 0.0410, "p99": 1}]
    sf.front(pts, viable=20)
    svg = sf.chart("t", "s", pts, "y", "x", (10, 1000), (0.01, 10))
    assert svg.count('class="hit"') == 1
    assert "generic: 150; 0.0399 W above idle; best" in svg and "simd: 148; 0.041 W above idle; not best" in svg
