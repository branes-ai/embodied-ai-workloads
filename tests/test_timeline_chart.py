"""scripts/charts.py's phase timeline and the micro-benchmarks page it draws."""
import re

import charts
import micro_benchmarks_page


def chart():
    return charts.timeline_chart(
        "t", [("a", "first", 1), ("b", "second", 2), ("c", "third", 3)],
        [("g", [("row", [("a", 2.0, "a"), ("b", 95.0, "b"), ("c", 1.5, "c")], None)])],
        axis_max=100, tick=20)


def test_segments_span_the_transaction_in_order():
    svg = chart()
    starts = [float(x) for x in re.findall(r'<rect class="bar s\d" x="([0-9.]+)"', svg)]
    assert starts == sorted(starts) and starts[0] == charts.TL_LABEL_W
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
