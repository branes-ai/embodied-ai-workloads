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


def _tick(v):
    return ("%g" % v) if v >= 0.001 else ("%.0e" % v)


def style_block():
    """The <style> for every chart on a page: emitted once, before the first chart."""
    return "<style>%s</style>" % STYLE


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


def latency_chart(title, groups):
    """An SVG for one chart.

    groups: [(machine, label, tooltip, {"p50_ms": .., "p99_ms": .., "max_ms": ..})], with
    each machine's groups next to each other. The machine's name labels its segment of
    rows; label (backend and memory space) labels each row.
    """
    # A log axis shows only positive, finite values; the raw-data tables keep the rest.
    groups = [(m, label, tip, {k: v for k, v in vals.items() if _plottable(v)})
              for m, label, tip, vals in groups]
    values = [g[3][k] for g in groups for _, k in SERIES if k in g[3]]
    if not values:
        return ""
    # The floor sits at least 2x below the smallest value, so its bar stays visible.
    lo = 10 ** math.floor(math.log10(min(values) / 2))
    hi = 10 ** math.ceil(math.log10(max(values)))
    if hi <= lo:
        hi = lo * 10
    decades = round(math.log10(hi / lo))
    plot_w = WIDTH - PLOT_X - RIGHT

    def x(v):
        return PLOT_X + plot_w * math.log10(v / lo) / decades

    row_h = len(SERIES) * BAR + (len(SERIES) - 1) * GAP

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
    for i, (name, _) in enumerate(SERIES, 1):
        out.append('<rect class="s%d" x="%d" y="26" width="10" height="10" rx="2"/>' % (i, lx))
        out.append('<text x="%d" y="35">%s</text>' % (lx + 14, name))
        lx += 50
    out.append('<text x="%d" y="35">latency, ms (log scale: each gridline is 10&#215;)</text>'
               % (lx + 6))

    # Decade gridlines over the plot's full height, labelled below it.
    for d in range(decades + 1):
        v = lo * 10 ** d
        xx = x(v)
        out.append('<line class="%s" x1="%.1f" x2="%.1f" y1="%d" y2="%.1f"/>'
                   % ("axis" if d == 0 else "grid", xx, xx, TOP - 6, plot_bottom + 4))
        out.append('<text x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                   % (xx, plot_bottom + 18, _tick(v)))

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
        for si, (name, key) in enumerate(SERIES):
            v = vals.get(key)
            if v is None:
                continue
            by = yy + si * (BAR + GAP)
            out.append('<path class="s%d bar" d="%s"><title>%s: %s %s ms</title></path>'
                       % (si + 1, bar_path(PLOT_X, by, x(v) - PLOT_X, BAR), escape(tip), name,
                          _fmt(v)))
    out.append("</svg>")
    return "".join(out)
