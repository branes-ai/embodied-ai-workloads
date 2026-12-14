"""Inline SVG charts for the results page: no dependencies, no JavaScript.

One chart compares like with like: one workload, one parameter set and one
number format. Its rows run down the left, grouped by machine: the machine's
name once per segment, then each backend and memory space it ran, with a gap
and a hairline between segments. Each row has three bars, the p50, p99 and max
latency, growing to the right on one logarithmic axis (the values in one chart
span two to three decades). Every bar has a <title>, which browsers show on
hover, and the page's raw-data tables hold every value.

Colors are the dataviz reference palette's first three categorical slots,
validated as a set in both modes (scripts/validate_palette.js: CVD worst
adjacent dE 12.6 light; the light-mode contrast warning is relieved by the
legend, the tooltips and the raw-data tables). The dark steps apply under
Starlight's data-theme="dark".
"""

import math
from html import escape

SERIES = (("p50", "p50_ms"), ("p99", "p99_ms"), ("max", "max_ms"))

STYLE = (
    ".eaw-chart{--c1:#257de0;--c2:#f47230;--c3:#00b894;--ink:#191919;--ink2:#666666;"
    "--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;max-width:100%;height:auto;"
    "font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}"
    ":root[data-theme='dark'] .eaw-chart{--c1:#338ced;--c2:#e76624;--c3:#00a888;--ink:#efefef;"
    "--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919}"
    ".eaw-chart .s1{fill:var(--c1)}.eaw-chart .s2{fill:var(--c2)}.eaw-chart .s3{fill:var(--c3)}"
    ".eaw-chart .grid{stroke:var(--grid);stroke-width:1}"
    ".eaw-chart .axis{stroke:var(--axis);stroke-width:1}"
    ".eaw-chart text{fill:var(--ink2);font-size:11px}"
    ".eaw-chart text.title{fill:var(--ink);font-size:13px;font-weight:600}"
    ".eaw-chart text.machine{fill:var(--ink);font-weight:600}"
    ".eaw-chart .bar:hover{opacity:.8}"
)

WIDTH = 680          # every chart the same width, so text renders at one size
MACHINE_W = 118      # the machine column
CONFIG_W = 104       # the backend and memory space column
PLOT_X = MACHINE_W + CONFIG_W   # where the bars start
RIGHT = 16
TOP = 64             # title, legend and the axis label above the plot
BAR = 6              # bar thickness (<= 24 px)
GAP = 2              # surface gap between a row's touching bars
ROW_PAD = 8          # air between rows in a segment
SEG_GAP = 16         # the spacer between machine segments, with a hairline in it
FONT_W = 6.2         # approximate advance of an 11 px character, for layout
BOLD_W = 7.0         # the same for the bold machine names
LINE_H = 13          # a wrapped label's line height


def _fmt(ms):
    """A latency for a tooltip: 3 significant digits, ms."""
    return "%.0f" % ms if ms >= 100 else "%.3g" % ms


def _pct(f):
    """A fraction as a percentage for a tooltip: 3 significant digits."""
    p = f * 100
    return "%.0f" % p if p >= 100 else "%.3g" % p


def _tick(v):
    return ("%g" % v) if v >= 0.001 else ("%.0e" % v)


def style_block():
    """The <style> for every chart on a page: emitted once, before the first chart."""
    return "<style>%s%s%s%s</style>" % (STYLE, SWEEP_STYLE, TIMELINE_STYLE, XUE_STYLE)


def bar_path(x, y, w, h, r=4):
    """A horizontal bar with a square baseline (left) and a rounded data end (right)."""
    r = min(r, h / 2, w)
    return ("M%.1f %.1fh%.1fa%.1f %.1f 0 0 1 %.1f %.1fv%.1fa%.1f %.1f 0 0 1 %.1f %.1fh%.1fz"
            % (x, y, w - r, r, r, r, r, h - 2 * r, r, r, -r, r, -(w - r)))


def _plottable(v):
    return isinstance(v, (int, float)) and math.isfinite(v) and v > 0


def _pieces(word, max_chars):
    """A word too long for a line, split after its underscores, then at max_chars."""
    if len(word) <= max_chars:
        return [word]
    parts = [p + "_" for p in word.split("_")[:-1]] + [word.split("_")[-1]]
    out = []
    for p in parts:
        if not p:
            continue
        while len(p) > max_chars:
            out.append(p[:max_chars])
            p = p[max_chars:]
        if out and len(out[-1]) + len(p) <= max_chars and out[-1].endswith("_"):
            out[-1] += p
        else:
            out.append(p)
    return out


def _wrap(text, width_px, char_w=BOLD_W):
    """Lines of at most width_px, split at spaces; a longer word (a hardware id with
    no display name) splits after its underscores, then at the column's width."""
    max_chars = max(1, int(width_px // char_w))
    lines, cur = [], ""
    for word in (p for w in text.split(" ") for p in _pieces(w, max_chars)):
        cand = (cur + " " + word) if cur else word
        if cur and len(cand) * char_w > width_px:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    lines.append(cur)
    return lines


PERCENT_SERIES = (("U", "u"), ("E", "e"))


def latency_chart(title, groups, series=SERIES, scale="log", unit="ms", caption=None):
    """An SVG for one chart.

    groups: [(machine, label, tooltip, {"p50_ms": .., "p99_ms": .., "max_ms": ..})], with
    each machine's groups next to each other. The machine's name labels its segment of
    rows; label (backend and memory space) labels each row. series: the bars of a row,
    (name, key). scale: "log" for latency in ms, or "linear" for fractions drawn as
    percentages from 0 (utilization and efficiency, PERCENT_SERIES). unit and caption:
    a log chart's unit in the tooltips and its axis caption (default: latency in ms).
    """
    linear = scale == "linear"

    def drawn(v):
        if linear:
            return isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
        return _plottable(v)

    # A log axis shows only positive, finite values; the raw-data tables keep the rest.
    groups = [(m, label, tip, {k: v for k, v in vals.items() if drawn(v)})
              for m, label, tip, vals in groups]
    values = [g[3][k] for g in groups for _, k in series if k in g[3]]
    if not values:
        return ""
    plot_w = WIDTH - PLOT_X - RIGHT
    if linear:
        # 0 to 100%, or past it in steps of 25% when a value is.
        lo, hi = 0.0, max(1.0, math.ceil(max(values) * 4) / 4)
        ticks = [i / 4 for i in range(int(round(hi * 4)) + 1)]

        def x(v):
            return PLOT_X + plot_w * v / hi
    else:
        # The floor sits at least 2x below the smallest value, so its bar stays visible.
        lo = 10 ** math.floor(math.log10(min(values) / 2))
        hi = 10 ** math.ceil(math.log10(max(values)))
        if hi <= lo:
            hi = lo * 10
        decades = round(math.log10(hi / lo))
        ticks = [lo * 10 ** d for d in range(decades + 1)]

        def x(v):
            return PLOT_X + plot_w * math.log10(v / lo) / decades

    row_h = len(series) * BAR + (len(series) - 1) * GAP

    # Segments: [machine, [row indexes]], in the order given.
    segments = []
    for gi, (machine, _, _, _) in enumerate(groups):
        if segments and segments[-1][0] == machine:
            segments[-1][1].append(gi)
        else:
            segments.append([machine, [gi]])

    # Lay the rows out; a segment is at least as tall as its wrapped machine name.
    layout, y = [], TOP
    seg_spans = []
    for si, (machine, rows) in enumerate(segments):
        if si:
            y += SEG_GAP
        start = y
        name_h = len(_wrap(machine, MACHINE_W - 12)) * LINE_H
        rows_h = len(rows) * row_h + (len(rows) - 1) * ROW_PAD
        pad = max(0.0, (name_h - rows_h) / 2)
        y += pad
        for ri, gi in enumerate(rows):
            layout.append((gi, y))
            y += row_h + (ROW_PAD if ri < len(rows) - 1 else 0)
        y += pad
        seg_spans.append((machine, start, y))
    plot_bottom = y
    height = int(math.ceil(plot_bottom + 30))

    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">' % (WIDTH, height, WIDTH,
                                                                     escape(title))]
    out.append('<text class="title" x="0" y="16">%s</text>' % escape(title))
    lx = 0
    for i, (name, _) in enumerate(series, 1):
        out.append('<rect class="s%d" x="%d" y="26" width="10" height="10" rx="2"/>' % (i, lx))
        out.append('<text x="%d" y="35">%s</text>' % (lx + 14, name))
        lx += 50
    out.append('<text x="%d" y="35">%s</text>'
               % (lx + 6, "utilization U and efficiency E, % (linear scale)" if linear
                  else escape(caption) if caption
                  else "latency, ms (log scale: each gridline is 10&#215;)"))

    # Gridlines over the plot's full height, labelled below it: decades, or quarters.
    for d, v in enumerate(ticks):
        xx = x(v)
        out.append('<line class="%s" x1="%.1f" x2="%.1f" y1="%d" y2="%.1f"/>'
                   % ("axis" if d == 0 else "grid", xx, xx, TOP - 6, plot_bottom + 4))
        out.append('<text x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                   % (xx, plot_bottom + 18, ("%d%%" % round(v * 100)) if linear else _tick(v)))

    # Segment spacers: a hairline across the labels and the plot, in each gap.
    for (_, _, prev_end), (_, start, _) in zip(seg_spans, seg_spans[1:]):
        yy = (prev_end + start) / 2
        out.append('<line class="axis" x1="0" x2="%d" y1="%.1f" y2="%.1f"/>'
                   % (WIDTH - RIGHT, yy, yy))
    # Machine names, centred on their segment.
    for machine, start, end in seg_spans:
        lines = _wrap(machine, MACHINE_W - 12)
        y0 = (start + end) / 2 - (len(lines) - 1) * LINE_H / 2 + 4
        for li, line in enumerate(lines):
            out.append('<text class="machine" x="0" y="%.1f">%s</text>'
                       % (y0 + li * LINE_H, escape(line)))
    # Rows: the configuration label and three bars.
    for gi, yy in layout:
        _, label, tip, vals = groups[gi]
        out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>'
                   % (PLOT_X - 8, yy + row_h / 2 + 4, escape(label)))
        for si, (name, key) in enumerate(series):
            v = vals.get(key)
            if v is None:
                continue
            by = yy + si * (BAR + GAP)
            shown = ("%s %s%%" % (name, _pct(v))) if linear else ("%s %s %s" % (name, _fmt(v), unit))
            out.append('<path class="s%d bar" d="%s"><title>%s: %s</title></path>'
                       % (si + 1, bar_path(PLOT_X, by, max(x(v) - PLOT_X, 0.5), BAR), escape(tip),
                          shown))
    out.append("</svg>")
    return "".join(out)


# ----------------------------------------------------------------------------
# The sweep chart: latency against a workload's size parameter, as small
# multiples, one panel per machine, on shared log axes. A line per memory space
# (the host's CPU path, and a device backend's device, shared and copy spaces),
# its color the same in every panel, its name at its end. A dashed reference
# line marks the loop's budget where the workload has one.

SPACE_ORDER = ("host", "device", "shared", "copy")
SPACE_CLASS = {"host": "s1", "device": "s2", "shared": "s3", "copy": "s4"}

SWEEP_STYLE = (
    ".eaw-chart{--c4:#f2a600}:root[data-theme='dark'] .eaw-chart{--c4:#d28e05}"
    ".eaw-chart .s4{fill:var(--c4)}"
    ".eaw-chart .l1{stroke:var(--c1)}.eaw-chart .l2{stroke:var(--c2)}"
    ".eaw-chart .l3{stroke:var(--c3)}.eaw-chart .l4{stroke:var(--c4)}"
    ".eaw-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
    ".eaw-chart .dot{stroke:var(--surface);stroke-width:2}"
    ".eaw-chart .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}"
    ".eaw-chart text.panel{fill:var(--ink);font-weight:600}"
)

PANEL_COLS = 2
PANEL_W = (WIDTH - 16) // PANEL_COLS        # 332: two panels and a gutter
PANEL_H = 168
PANEL_GAP = 28                               # between panel rows
P_LEFT, P_RIGHT, P_TOP, P_BOTTOM = 40, 50, 22, 30   # inside a panel; P_RIGHT: the least room for end labels


def _space_label(space, backend):
    return "host (cpu)" if space == "host" else space


def sweep_chart(title, param, panels, budget=None, series=None, value="p50_ms", scale="log",
                note=None):
    """An SVG of small multiples: latency (p50) against the parameter `param`.

    value: the key of each point's dict that is drawn. scale: "log" (latency), or
    "linear" for a fraction from 0, drawn as a percentage (utilization, efficiency).
    note: the line under the legend, instead of the latency one.

    panels: [(machine, backend, {key: [(x, {"p50_ms":.., "p99_ms":.., "max_ms":..}, tip)]})
    [, {key: end label}]], in order; a line's end label is its key unless given.
    series: [(key, legend label, color class)], the lines in drawing order, by default the
    memory spaces; lines that share a legend label and color share one legend entry.
    budget: (ms, label) for a reference line, or None.
    """
    if series is None:
        series = [(s, _space_label(s, None), SPACE_CLASS[s]) for s in SPACE_ORDER]
    panels = [tuple(p) + ({},) * (4 - len(p)) for p in panels]
    linear = scale == "linear"

    def drawn(v):
        if linear:
            return isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
        return _plottable(v)

    pts = [(xv, lat[value]) for _, _, by, _ in panels for s in by.values()
           for xv, lat, _ in s if drawn(lat.get(value)) and xv > 0]
    if not pts:
        return ""
    xs = sorted({x for x, _ in pts})
    ys = [y for _, y in pts] + ([budget[0]] if budget else [])
    if linear:
        # From 0 to 100%, or past it in steps of 25% when a value is (E over 100%
        # marks a server other than the one the peak counts).
        lo, hi = 0.0, max(1.0, math.ceil(max(ys) * 4) / 4)
        ticks = [i / 4 for i in range(int(round(hi * 4)) + 1)]
    else:
        lo = 10 ** math.floor(math.log10(min(ys) / 1.2))
        hi = 10 ** math.ceil(math.log10(max(ys) * 1.05))
        decades = max(1, round(math.log10(hi / lo)))
        ticks = [lo * 10 ** d for d in range(decades + 1)]
    x_lo, x_hi = math.log2(xs[0]), math.log2(xs[-1])
    # The right margin holds the lines' end labels, 7 px past their last point: wide
    # enough for the longest, and never narrower than P_RIGHT.
    longest = max((len(end_labels.get(k, k)) for _, _, by, end_labels in panels
                   for k in by), default=0)
    p_right = max(P_RIGHT, math.ceil(7 + longest * FONT_W) + 2)
    plot_w = PANEL_W - P_LEFT - p_right
    plot_h = PANEL_H - P_TOP - P_BOTTOM

    def px(xv):
        return P_LEFT + (plot_w * (math.log2(xv) - x_lo) / (x_hi - x_lo) if x_hi > x_lo else plot_w / 2)

    def py(v):
        if linear:
            return P_TOP + plot_h * (1 - v / hi)
        return P_TOP + plot_h * (1 - math.log10(v / lo) / decades)

    def tick(v):
        return "%d%%" % round(v * 100) if linear else _tick(v)

    shown = []    # the legend: one entry per label and color, in order
    for key, label, cls in series:
        if any(key in by for _, _, by, _ in panels) and (label, cls) not in shown:
            shown.append((label, cls))
    rows = (len(panels) + PANEL_COLS - 1) // PANEL_COLS
    top = 64
    height = top + rows * PANEL_H + (rows - 1) * PANEL_GAP + 18

    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">' % (WIDTH, height, WIDTH,
                                                                     escape(title))]
    out.append('<text class="title" x="0" y="16">%s</text>' % escape(title))
    lx = 0
    for label, cls in shown:
        out.append('<rect class="%s" x="%d" y="26" width="10" height="10" rx="2"/>'
                   % (cls, lx))
        out.append('<text x="%d" y="35">%s</text>' % (lx + 14, escape(label)))
        lx += 22 + int(len(label) * FONT_W)
    note = note or "p50 latency, ms, against %s (log scales)" % param
    if budget:
        note += "; dashed: %s" % budget[1]
    out.append('<text x="0" y="52">%s</text>' % escape(note))

    for pi, (machine, backend, by, end_labels) in enumerate(panels):
        ox = (pi % PANEL_COLS) * (PANEL_W + 16)
        oy = top + (pi // PANEL_COLS) * (PANEL_H + PANEL_GAP)
        out.append('<g transform="translate(%d %d)">' % (ox, oy))
        name = machine if backend == "cpu" else "%s · %s" % (machine, backend)
        out.append('<text class="panel" x="0" y="12">%s</text>' % escape(name))
        for d, v in enumerate(ticks):
            yy = py(v)
            out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>'
                       % ("axis" if d == 0 else "grid", P_LEFT, PANEL_W - p_right, yy, yy))
            out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>'
                       % (P_LEFT - 5, yy + 4, tick(v)))
        for xv in xs:
            out.append('<text x="%.1f" y="%d" text-anchor="middle">%g</text>'
                       % (px(xv), PANEL_H - P_BOTTOM + 16, xv))
        if budget:
            yb = py(budget[0])
            out.append('<line class="budget" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>'
                       % (P_LEFT, PANEL_W - p_right, yb, yb))
        ends = []
        for s, _, cls in series:
            line = sorted((p for p in by.get(s, []) if drawn(p[1].get(value)) and p[0] > 0),
                          key=lambda p: p[0])
            if not line:
                continue
            path = " ".join("%s%.1f %.1f" % ("M" if i == 0 else "L", px(xv), py(lat[value]))
                            for i, (xv, lat, _) in enumerate(line))
            out.append('<path class="line l%s" d="%s"/>' % (cls[1], path))
            for xv, lat, tip in line:
                extra = ", ".join("%s %s ms" % (n, _fmt(lat[k])) for n, k in SERIES
                                  if _plottable(lat.get(k)))
                out.append('<circle class="%s dot" cx="%.1f" cy="%.1f" r="4"><title>%s%s</title>'
                           '</circle>' % (cls, px(xv), py(lat[value]), escape(tip),
                                          (": " + extra) if extra else ""))
            last = line[-1]
            ends.append([py(last[1][value]), px(last[0]), end_labels.get(s, s)])
        # Direct labels at the line ends, nudged apart where they would collide.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 12)
        for yy, xx, label in ends:
            out.append('<text x="%.1f" y="%.1f">%s</text>' % (xx + 7, yy + 4, escape(label)))
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


# Phase timelines: one row per transaction, drawn from its start (0) to its end
# on one linear time axis, as touching colored segments, one per phase, with a
# 2 px surface gap between them. Each segment is labelled above the bar with
# its phase and its duration, starting at the segment's start, where a tick
# rises from the bar; a label that would collide with the one before it goes up
# a lane. Each bar ends with its total.
# Labels wear the text inks; the color of a segment carries its phase, named in
# the legend and in the label, and in a <title> shown on hover.

TL_LABEL_W = 176     # the row-label column
TL_RIGHT = 70        # room for the total at a bar's end
TL_BAR = 16          # a transaction's bar
TL_THIN = 8          # a row whose segments carry no labels (one op inside a chain)
TL_LANE = 14         # one label lane above a bar
TL_ROW_PAD = 10
TL_GROUP_GAP = 14

TIMELINE_STYLE = (
    ".eaw-chart .lead{stroke:var(--axis);stroke-width:1}"
    ".eaw-chart text.total{fill:var(--ink);font-weight:600}"
    ".eaw-chart text.seg{fill:var(--ink);paint-order:stroke;stroke:var(--surface);"
    "stroke-width:4px;stroke-linejoin:round}"
)


def _us(v):
    """A duration in microseconds, 3 significant digits."""
    return "%.0f" % v if v >= 100 else ("%.3g" % v)


def timeline_chart(title, phases, groups, axis_max, tick, axis_label="cumulative duration, µs"):
    """A phase timeline chart.

    phases: [(key, legend name, slot)]: slot 1 to 3 of the palette, fixed per
    phase so that a phase keeps its color from chart to chart.
    groups: [(group name or None, [row])]; a row is (label, [(phase key,
    microseconds, segment label)], note) where the note, if any, follows the
    total. axis_max and tick: the time axis in microseconds. The segments are a
    transaction's phases in the order they start, each as long as it lasts; a
    phase measured as one sum of work before and after another (a driver's
    submit and its wake-up) is one segment, so the axis is cumulative duration,
    not a measured clock, unless axis_label says otherwise.
    """
    slot = {k: "s%d" % n for k, _, n in phases}
    name = {k: v for k, v, _ in phases}
    plot_x = TL_LABEL_W
    plot_w = WIDTH - TL_LABEL_W - TL_RIGHT
    sx = plot_w / axis_max
    out_rows = []
    y = 58
    for g, rows in groups:
        if g:
            out_rows.append('<text class="machine" x="0" y="%.1f">%s</text>' % (y + 11, escape(g)))
            y += 20
        for label, segs, note in rows:
            thin = all(seg_label is None for _, _, seg_label in segs)
            h = TL_THIN if thin else TL_BAR
            # The label lanes: each label starts at its segment, in the lowest lane
            # where it clears the label before it.
            placed, lane_end, x0 = [], [], plot_x
            for k, us, seg_label in segs:
                if seg_label is not None:
                    text = "%s %s µs" % (seg_label, _us(us))
                    tw = len(text) * FONT_W
                    lx = min(x0 + 1, WIDTH - 2 - tw)
                    lane = next((i for i, e in enumerate(lane_end) if lx >= e + 8), len(lane_end))
                    if lane == len(lane_end):
                        lane_end.append(0)
                    lane_end[lane] = lx + tw
                    placed.append((x0, lx, lane, text))
                x0 += us * sx
            top = y + (0 if thin else len(lane_end) * TL_LANE + 4)
            lines = _wrap(label, TL_LABEL_W - 10, FONT_W)
            for i, ln in enumerate(lines):
                out_rows.append('<text x="0" y="%.1f">%s</text>'
                                % (top + h / 2 + 4 + (i - (len(lines) - 1) / 2) * LINE_H, escape(ln)))
            # The ticks first, then the labels, whose halo hides a tick passing behind.
            for sx0, lx, lane, text in placed:
                out_rows.append('<path class="lead" d="M%.1f %.1fV%.1f" fill="none"/>'
                                % (sx0 + 0.5, top, top - 4 - lane * TL_LANE))
            for sx0, lx, lane, text in placed:
                out_rows.append('<text class="seg" x="%.1f" y="%.1f">%s</text>'
                                % (lx + 3, top - 6 - lane * TL_LANE, escape(text)))
            x = plot_x
            total = 0.0
            for j, (k, us, seg_label) in enumerate(segs):
                w = us * sx
                gap = 2 if j < len(segs) - 1 else 0
                bw = max(w - gap, 1.0)
                tip = "%s: %s, %s µs" % (label, name[k], _us(us))
                if j == len(segs) - 1:
                    shape = '<path class="bar %s" d="%s"><title>%s</title></path>' % (
                        slot[k], bar_path(x, top, bw, h), escape(tip))
                else:
                    shape = ('<rect class="bar %s" x="%.1f" y="%.1f" width="%.1f" height="%d">'
                             '<title>%s</title></rect>' % (slot[k], x, top, bw, h, escape(tip)))
                out_rows.append(shape)
                x += w
                total += us
            tot = "%s µs" % _us(total) + (" " + note if note else "")
            out_rows.append('<text class="total" x="%.1f" y="%.1f">%s</text>'
                            % (x + 6, top + h / 2 + 4, escape(tot)))
            y = top + h + TL_ROW_PAD + (max(0, len(lines) - 2) * LINE_H)
        y += TL_GROUP_GAP
    axis_y = y
    height = axis_y + 34
    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">'
           % (WIDTH, height, WIDTH, escape(title))]
    out.append('<text class="title" x="0" y="16">%s</text>' % escape(title))
    lx = 0
    for k, n, _ in phases:
        out.append('<rect class="%s" x="%.1f" y="28" width="10" height="10" rx="2"/>' % (slot[k], lx))
        out.append('<text x="%.1f" y="37">%s</text>' % (lx + 14, escape(n)))
        lx += 14 + len(n) * FONT_W + 18
    t = 0.0
    while t <= axis_max + 1e-9:
        gx = plot_x + t * sx
        out.append('<line class="grid" x1="%.1f" x2="%.1f" y1="50" y2="%.1f"/>' % (gx, gx, axis_y))
        out.append('<text x="%.1f" y="%.1f" text-anchor="middle">%g</text>' % (gx, axis_y + 14, t))
        t += tick
    out.append('<line class="axis" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>'
               % (plot_x, plot_x + plot_w, axis_y, axis_y))
    out.append('<text x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
               % (plot_x + plot_w / 2, axis_y + 29, escape(axis_label)))
    out.extend(out_rows)
    out.append("</svg>")
    return "".join(out)


# ----------------------------------------------------------------------------
# XUE charts: throughput X on the left axis, utilization U and efficiency E on
# the right, both logarithmic, in one plot. The two axes span the same number of
# decades, so one set of gridlines serves both: each gridline is 10x on either
# axis. The axis a series reads against is in its legend entry, and in its mark:
# X is solid (a line, or a bar at the nominal size), U and E are dashed lines or
# dots. Hover shows a point's three values.

XUE_STYLE = (
    ".eaw-chart .xu{stroke-dasharray:6 3}.eaw-chart .xe{stroke-dasharray:2 3}"
    ".eaw-chart .hit{fill:transparent}.eaw-chart .hit:hover{fill:var(--grid);opacity:.5}"
    ".eaw-chart .key{stroke-width:2.5;fill:none}"
)
XUE_SERIES = (("x", "X, throughput: GFLOP/s, left axis", "1", ""),
              ("u", "U, utilization: right axis", "2", " xu"),
              ("e", "E, efficiency: right axis", "3", " xe"))
XP_LEFT, XP_RIGHT, XP_TOP, XP_BOTTOM = 44, 50, 36, 30
XPANEL_H = 176


def _pct_tick(v):
    p = v * 100
    return ("%g%%" % p) if p >= 0.001 else ("1e%d%%" % round(math.log10(p)))


def _dual_axes(xvals, pvals):
    """(x_lo, p_lo, decades): log axes for X (GFLOP/s) and the percentages, with as many
    decades each, so their gridlines coincide. The percentage axis tops at 100%."""
    x_hi = 10 ** math.ceil(math.log10(max(xvals) * 1.05))
    x_dec = math.log10(x_hi) - math.floor(math.log10(min(xvals) / 1.2))
    p_hi = max(1.0, 10 ** math.ceil(math.log10(max(pvals) / 1.06))) if pvals else 1.0
    p_dec = (math.log10(p_hi) - math.floor(math.log10(min(pvals) / 1.2))) if pvals else 1
    decades = int(max(1, round(x_dec), round(p_dec)))
    return x_hi / 10 ** decades, p_hi / 10 ** decades, decades


def _xue_legend(out, y=26):
    lx = 0
    for _, label, c, dash in XUE_SERIES:
        out.append('<line class="key l%s%s" x1="%d" x2="%d" y1="%d" y2="%d"/>'
                   % (c, dash, lx, lx + 18, y + 5, y + 5))
        out.append('<text x="%d" y="%d">%s</text>' % (lx + 23, y + 9, escape(label)))
        lx += 33 + int(len(label) * FONT_W)


def xue_sweep_chart(title, param, panels, note=None):
    """Small multiples of X, U and E against `param`, one panel per run configuration.

    panels: [(name, [(param value, x GFLOP/s, u, e or None, tip)])], in order.
    """
    pts = [p for _, ps in panels for p in ps if p[0] > 0 and _plottable(p[1])]
    if not pts:
        return ""
    xs = sorted({p[0] for p in pts})
    pvals = [v for p in pts for v in (p[2], p[3]) if _plottable(v)]
    x_lo, p_lo, decades = _dual_axes([p[1] for p in pts], pvals)
    a_lo, a_hi = math.log2(xs[0]), math.log2(xs[-1])
    plot_w = PANEL_W - XP_LEFT - XP_RIGHT
    plot_h = max(XPANEL_H - XP_TOP - XP_BOTTOM, 24 * decades)    # a decade at least 24 px
    panel_h = plot_h + XP_TOP + XP_BOTTOM

    def px(a):
        return XP_LEFT + (plot_w * (math.log2(a) - a_lo) / (a_hi - a_lo) if a_hi > a_lo else plot_w / 2)

    def py(v, lo):
        return XP_TOP + plot_h * (1 - math.log10(v / lo) / decades)

    rows = (len(panels) + PANEL_COLS - 1) // PANEL_COLS
    top = 64
    height = top + rows * panel_h + (rows - 1) * PANEL_GAP + 18
    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">' % (WIDTH, height, WIDTH, escape(title))]
    out.append('<text class="title" x="0" y="16">%s</text>' % escape(title))
    _xue_legend(out)
    out.append('<text x="0" y="56">%s</text>' % escape(
        note or "against %s; log scales, each gridline 10× on both axes" % param))
    for pi, (name, ps) in enumerate(panels):
        ox = (pi % PANEL_COLS) * (PANEL_W + 16)
        oy = top + (pi // PANEL_COLS) * (panel_h + PANEL_GAP)
        out.append('<g transform="translate(%d %d)">' % (ox, oy))
        out.append('<text class="panel" x="0" y="12">%s</text>' % escape(name))
        out.append('<text x="0" y="28">GFLOP/s</text>')
        out.append('<text x="%d" y="28" text-anchor="end">U, E</text>' % PANEL_W)
        for d in range(decades + 1):
            yy = XP_TOP + plot_h * (1 - d / decades)
            out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>'
                       % ("axis" if d == 0 else "grid", XP_LEFT, PANEL_W - XP_RIGHT, yy, yy))
            out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>'
                       % (XP_LEFT - 5, yy + 4, _tick(x_lo * 10 ** d)))
            out.append('<text x="%d" y="%.1f">%s</text>'
                       % (PANEL_W - XP_RIGHT + 5, yy + 4, _pct_tick(p_lo * 10 ** d)))
        for a in xs:
            out.append('<text x="%.1f" y="%d" text-anchor="middle">%g</text>'
                       % (px(a), panel_h - XP_BOTTOM + 16, a))
        line = sorted((p for p in ps if p[0] > 0), key=lambda p: p[0])
        for i, (key, _, c, dash) in enumerate(XUE_SERIES):
            lo = x_lo if key == "x" else p_lo
            seq = [(p[0], p[1 + i], p[4]) for p in line if _plottable(p[1 + i])]
            if not seq:
                continue
            path = " ".join("%s%.1f %.1f" % ("M" if j == 0 else "L", px(a), py(v, lo))
                            for j, (a, v, _) in enumerate(seq))
            out.append('<path class="line l%s%s" d="%s"/>' % (c, dash, path))
            for a, v, tip in seq:
                out.append('<circle class="s%s dot" cx="%.1f" cy="%.1f" r="%s"><title>%s</title></circle>'
                           % (c, px(a), py(v, lo), "4" if key == "x" else "3.5", escape(tip)))
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


XB_LEFT, XB_RIGHT = 52, 54


def vbar_path(x, top, w, bottom, r=4):
    """A vertical bar with a square baseline (bottom) and a rounded data end (top)."""
    h = max(bottom - top, 0.5)
    r = min(r, w / 2, h)
    return ("M%.1f %.1fv%.1fa%.1f %.1f 0 0 1 %.1f %.1fh%.1fa%.1f %.1f 0 0 1 %.1f %.1fv%.1fz"
            % (x, bottom, -(h - r), r, r, r, -r, w - 2 * r, r, r, r, r, h - r))


def xue_bar_chart(title, groups):
    """X, U and E of each run at one size: a column per run, grouped by machine, X as a
    bar on the left axis, U and E as dots on the right.

    groups: [(machine, run label, tip, x, u, e or None)], each machine's runs together.
    """
    groups = [g for g in groups if _plottable(g[3])]
    if not groups:
        return ""
    pvals = [v for g in groups for v in (g[4], g[5]) if _plottable(v)]
    x_lo, p_lo, decades = _dual_axes([g[3] for g in groups], pvals)
    segs = []
    for g in groups:
        if segs and segs[-1][0] == g[0]:
            segs[-1][1].append(g)
        else:
            segs.append([g[0], [g]])
    plot_w = WIDTH - XB_LEFT - XB_RIGHT
    slots = len(groups) + len(segs) - 1          # a slot's gap between machines
    slot = plot_w / slots
    names = {m: _wrap(m, len(runs) * slot - 4) for m, runs in segs}
    # Below the caption: the machine names (their last line just above the plot), then the plot.
    XB_TOP = 64 + max(len(v) for v in names.values()) * LINE_H + 22
    plot_h = 220
    longest = max(len(g[1]) for g in groups)
    label_h = int(longest * FONT_W * 0.72) + 14
    plot_bottom = XB_TOP + plot_h
    height = plot_bottom + label_h + 8

    def py(v, lo):
        return XB_TOP + plot_h * (1 - math.log10(v / lo) / decades)

    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">' % (WIDTH, height, WIDTH, escape(title))]
    out.append('<text class="title" x="0" y="16">%s</text>' % escape(title))
    _xue_legend(out)
    out.append('<text x="0" y="56">log scales, each gridline 10× on both axes; X is the bar, '
               'U and E the dots</text>')
    out.append('<text x="0" y="%d">GFLOP/s</text>' % (XB_TOP - 10))
    out.append('<text x="%d" y="%d" text-anchor="end">U, E</text>' % (WIDTH, XB_TOP - 10))
    for d in range(decades + 1):
        yy = XB_TOP + plot_h * (1 - d / decades)
        out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>'
                   % ("axis" if d == 0 else "grid", XB_LEFT, WIDTH - XB_RIGHT, yy, yy))
        out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>'
                   % (XB_LEFT - 5, yy + 4, _tick(x_lo * 10 ** d)))
        out.append('<text x="%d" y="%.1f">%s</text>'
                   % (WIDTH - XB_RIGHT + 5, yy + 4, _pct_tick(p_lo * 10 ** d)))
    i = 0
    hits = []
    for si, (machine, runs) in enumerate(segs):
        if si:
            xx = XB_LEFT + (i + 0.5) * slot
            out.append('<line class="axis" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>'
                       % (xx, xx, XB_TOP - 6 - len(max(names.values(), key=len)) * LINE_H, plot_bottom))
            i += 1
        x0 = XB_LEFT + i * slot
        lines = names[machine]
        for li, line in enumerate(lines):
            out.append('<text class="machine" x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                       % (x0 + len(runs) * slot / 2, XB_TOP - 12 + li * LINE_H - (len(lines) - 1) * LINE_H,
                          escape(line)))
        for _, label, tip, x, u, e in runs:
            c = XB_LEFT + (i + 0.5) * slot
            bw = max(3.0, min(12.0, slot * 0.36))
            yx = py(x, x_lo)
            out.append('<path class="s1 bar" d="%s"/>' % vbar_path(c - bw - 1, yx, bw, plot_bottom))
            for v, cls in ((u, "s2"), (e, "s3")):
                if _plottable(v):
                    out.append('<circle class="%s dot" cx="%.1f" cy="%.1f" r="4"/>'
                               % (cls, c + 4, py(v, p_lo)))
            out.append('<text x="%.1f" y="%d" text-anchor="end" transform="rotate(-45 %.1f %d)">%s</text>'
                       % (c + 3, plot_bottom + 12, c + 3, plot_bottom + 12, escape(label)))
            hits.append('<rect class="hit" x="%.1f" y="%d" width="%.1f" height="%d"><title>%s</title></rect>'
                        % (c - slot / 2, XB_TOP, slot, plot_h, escape(tip)))
            i += 1
    out += hits
    out.append("</svg>")
    return "".join(out)
