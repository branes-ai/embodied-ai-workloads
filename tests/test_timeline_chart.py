"""scripts/charts.py's phase timeline and the micro-benchmarks page it draws."""
import re

import charts
import micro_benchmarks_page


def chart():
    return charts.timeline_chart(
        "t", [("a", "first", 1), ("b", "second", 2), ("c", "third", 3)],
        [("g", [("row", [("a", 2.0, "a"), ("b", 95.0, "b"), ("c", 1.5, "c")], None)])],
        axis_max=100, tick=20)


def test_segments_are_placed_on_the_time_axis():
    svg = chart()
    scale = (charts.WIDTH - charts.TL_LABEL_W - charts.TL_RIGHT) / 100
    starts = [float(x) for x in re.findall(r'<rect class="bar s\d" x="([0-9.]+)"', svg)]
    assert starts == [round(charts.TL_LABEL_W + t * scale, 1) for t in (0.0, 2.0)]
    # the last segment starts at 97 µs and ends at 98.5, where the total is written
    last = re.search(r'<path class="bar s3" d="M([0-9.]+) [0-9.]+h([0-9.]+)a([0-9.]+)', svg)
    x, run, r = (float(v) for v in last.groups())
    assert abs(x - (charts.TL_LABEL_W + 97 * scale)) < 0.06
    assert abs(x + run + r - (charts.TL_LABEL_W + 98.5 * scale)) < 0.06
    total = float(re.search(r'<text class="total" x="([0-9.]+)"', svg).group(1))
    assert abs(total - (charts.TL_LABEL_W + 98.5 * scale + 6)) < 0.06
    # one segment per phase, each in its phase's fixed slot, the last with a rounded end
    assert re.findall(r'class="bar (s\d)"', svg) == ["s1", "s2", "s3"]
    assert svg.count("<path class=\"bar s3\"") == 1
    assert ">98.5 µs</text>" in svg          # the total at the bar's end


def test_every_segment_is_labelled_with_its_duration_and_has_a_tooltip():
    svg = chart()
    for text in ("a 2 µs", "b 95 µs", "c 1.5 µs"):
        assert ">%s</text>" % text in svg
    assert svg.count("<title>") == 3


def test_colliding_labels_go_up_a_lane():
    svg = chart()
    ys = sorted({float(y) for y in re.findall(r'<text class="seg" x="[0-9.]+" y="([0-9.]+)"', svg)})
    assert len(ys) >= 2     # "a" and "b" start 2 µs apart: they cannot share a lane


def test_the_micro_benchmarks_page_is_current():
    page = open(micro_benchmarks_page.PAGE, encoding="utf-8").read()
    assert micro_benchmarks_page.section() in page


def test_a_legend_wider_than_the_chart_wraps_and_moves_the_plot_down():
    # Six longer stage names do not fit on one line of 680 px (the ISR's six do, issue #98).
    names = ["IMU propagation (200 Hz)", "VIO update (20 Hz)", "Detection (30 Hz)",
             "Tracking (20 Hz)", "Mapping (1 Hz)", "Control (100 Hz)"]
    phases = [(n, n, i + 1) for i, n in enumerate(names)]
    one = chart()
    six = charts.timeline_chart("t", phases, [("g", [("row", [(n, 1.0, None) for n in names], None)])],
                                axis_max=10, tick=2)
    items = re.findall(r'<rect class="s\d" x="([0-9.]+)" y="(\d+)"', six)
    texts = re.findall(r'<text x="([0-9.]+)" y="(\d+)">([^<]*\(\d+ Hz\))</text>', six)
    assert len(items) == 6 and [t for _, _, t in texts] == names   # every entry, in order
    assert len({y for _, y in items}) == 2                       # two lines
    assert all(float(x) + len(t) * charts.FONT_W <= charts.WIDTH for x, _, t in texts)
    assert 'y1="66"' in six and 'y1="50"' in one                 # the grid starts a line lower
