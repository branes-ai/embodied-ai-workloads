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
    return "<style>%s%s</style>" % (STYLE, SWEEP_STYLE)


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


def latency_chart(title, groups, series=SERIES, scale="log"):
    """An SVG for one chart.

    groups: [(machine, label, tooltip, {"p50_ms": .., "p99_ms": .., "max_ms": ..})], with
    each machine's groups next to each other. The machine's name labels its segment of
    rows; label (backend and memory space) labels each row. series: the bars of a row,
    (name, key). scale: "log" for latency in ms, or "linear" for fractions drawn as
    percentages from 0 (utilization and efficiency, PERCENT_SERIES).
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
            shown = ("%s %s%%" % (name, _pct(v))) if linear else ("%s %s ms" % (name, _fmt(v)))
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
