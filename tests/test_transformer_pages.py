"""The transformer's GPU runs on the class pages (#7): the vendor ceiling (--part gemms)
drawn apart from the workload's runs, and the GPU's own time by kernel."""

import copy
import json

import results_page
import run

D256 = {"d_model": 256, "heads": 4, "ffn": 1024, "layers": 1}


def _encoder(seq, p50, machine="arduino_ventuno_q", backend="vulkan", space="shared",
             extra=None, utilization=None, stamp="2026-12-22T06:00:00Z"):
    params = dict(D256, seq=seq, **(extra or {}))
    r = {"id": "encoder/%s/%s/%s/f32/seq=%s%s/%s" % (machine, backend, space, seq,
                                                     "/part=gemms" if extra else "", stamp),
         "model_id": "encoder", "hardware_id": machine, "variant": "f32",
         "conditions": {"batch_size": 1, "warmup_iterations": 5, "test_iterations": 100,
                        "backend": backend, "memory_space": space, "parameters": params},
         "latency": {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2},
         "precision": {"number_format": "f32", "reference_format": "f64", "max_rel_error": 1e-7},
         "timestamp": stamp}
    if utilization:
        r["utilization"] = utilization
    return r


def _load(tmp_path, runs):
    for i, r in enumerate(runs):
        d = tmp_path / r["hardware_id"] / "2026-12-22-transformer-gpu"
        d.mkdir(parents=True, exist_ok=True)
        (d / ("%d_" % i + run.safe_name(r))).write_text(json.dumps(r))
    return results_page.load(str(tmp_path))


def _sweep(space, scale, **kw):
    return [_encoder(n, scale * n / 64, space=space, **kw) for n in (64, 128, 197)]


GEMMS = {"part": "gemms"}


def test_a_ceiling_is_its_own_series_never_a_device_run(tmp_path):
    results = _load(tmp_path, _sweep("shared", 10.0) + _sweep("device", 2.0, extra=GEMMS) +
                    _sweep("host", 6.0, backend="cpu"))
    cls = next(c for c in results_page.classes(results) if "encoder" in c["workloads"])
    page = results_page.render_latency(cls, results)
    assert "ceiling (the products alone)" in page
    assert "vulkan · ceiling" in page
    # The ceiling is the only device-memory run, and the page never calls it that.
    assert "vulkan · device" not in page
    assert sum(1 for _, r in results if results_page.is_ceiling(r)) == 3


def test_the_data_page_keeps_the_ceilings_own_space(tmp_path):
    results = _load(tmp_path, _sweep("device", 2.0, extra=GEMMS))
    rows = results_page.index_rows(results)
    assert {row["memory_space"] for row in rows} == {"device"}


def test_no_pipeline_stage_places_a_ceiling(tmp_path):
    results = _load(tmp_path, [_encoder(197, 2.0, space="device", extra=GEMMS),
                               _encoder(197, 9.0, space="shared")])
    stage = {"workload": "encoder", "params": {"seq": 197}}
    runs = results_page._stage_runs(stage, results)
    assert [r["conditions"]["memory_space"] for r in runs] == ["shared"]


TIMESTAMPS = {"operator": "fma", "work_per_update": 1e8, "server": "gpu", "server_units": 1,
              "window_s": 10.0, "busy_s": 4.0, "utilization": 0.4, "source": "gpu_timestamps",
              "busy_by_kernel": {"sgemm_staged": 3.0, "sepilogue": 0.75, "srownorm": 0.25}}


def test_the_summary_has_the_gpu_time_by_kernel_at_the_nominal_size(tmp_path):
    runs = [_encoder(n, 5.0, utilization=dict(TIMESTAMPS)) for n in (64, 128, 197)]
    results = _load(tmp_path, runs)
    cls = next(c for c in results_page.classes(results) if "encoder" in c["workloads"])
    page = results_page.render_summary(cls, results)
    assert "### GPU time by kernel" in page
    rows = [l for l in page.splitlines() if l.startswith("| Ventuno")]
    rows = [l for l in rows if "sgemm_staged" in l]
    assert len(rows) == 1                       # the nominal size only, seq = 197
    assert "sgemm_staged 75%, sepilogue 18.8%, srownorm 6.25%" in rows[0]
    assert "| 40% |" in rows[0]


def test_no_kernel_table_without_gpu_timestamps(tmp_path):
    other = dict(TIMESTAMPS, source="kgsl_gpubusy")
    del other["busy_by_kernel"]
    results = _load(tmp_path, [_encoder(197, 5.0, utilization=other)])
    cls = next(c for c in results_page.classes(results) if "encoder" in c["workloads"])
    assert "GPU time by kernel" not in results_page.render_summary(cls, results)
