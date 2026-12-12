"""Inline SVG charts for the results page: no dependencies, no JavaScript.

One chart compares like with like: one workload, one parameter set and one
number format. Each machine, backend and memory space is a group of three
columns, the p50, p99 and max latency, on one logarithmic axis (the values
in one chart span two to three decades). Every column has a <title>, which
browsers show on hover, and the page's raw-data tables hold every value.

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
    ".eaw-chart .col:hover{opacity:.8}"
)

WIDTH = 680       # the chart's width, until MIN_PITCH widens it, so text renders at one size
MIN_PITCH = 30.0  # narrowest group: 4 px columns; past it the chart widens instead
LEFT, RIGHT, TOP, PLOT_H = 52, 8, 56, 220
GAP = 2           # surface gap between a group's touching columns
FONT_W = 6.2      # approximate advance of an 11 px character, for layout
BOLD_W = 7.0      # the same for the bold machine names


def _fmt(ms):
    """A latency for a tooltip: 3 significant digits, ms."""
    return "%.0f" % ms if ms >= 100 else "%.3g" % ms


def _tick(v):
    return ("%g" % v) if v >= 0.001 else ("%.0e" % v)


def style_block():
    """The <style> for every chart on a page: emitted once, before the first chart."""
    return "<style>%s</style>" % STYLE


def column_path(x, y, w, h, r=4):
    """A column with a rounded data end (top) and a square baseline."""
    r = min(r, w / 2, h)
    return ("M%.1f %.1fv%.1fa%.1f %.1f 0 0 1 %.1f %.1fh%.1fa%.1f %.1f 0 0 1 %.1f %.1fv%.1fz"
            % (x, y + h, -(h - r), r, r, r, -r, w - 2 * r, r, r, r, r, h - r))


def _plottable(v):
    return isinstance(v, (int, float)) and math.isfinite(v) and v > 0


def _wrap(text, width_px):
    """One line, or two split at the space nearest the middle when it does not fit."""
    if len(text) * BOLD_W <= width_px or " " not in text:
        return [text]
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return [text[:cut], text[cut + 1:]]


def latency_chart(title, groups):
    """An SVG for one chart.

    groups: [(machine, label, tooltip, {"p50_ms": .., "p99_ms": .., "max_ms": ..})], with
    each machine's groups next to each other. The axis has two tiers: the group's label
    (backend and memory space) under each group, and the machine's name once under its run.
    """
    # A log axis shows only positive, finite values; the raw-data tables keep the rest.
    groups = [(m, label, tip, {k: v for k, v in vals.items() if _plottable(v)})
              for m, label, tip, vals in groups]
    values = [g[3][k] for g in groups for _, k in SERIES if k in g[3]]
    if not values:
        return ""
    # The floor sits at least 2x below the smallest value, so its column stays visible.
    lo = 10 ** math.floor(math.log10(min(values) / 2))
    hi = 10 ** math.ceil(math.log10(max(values)))
    if hi <= lo:
        hi = lo * 10
    decades = round(math.log10(hi / lo))

    def y(v):
        return TOP + PLOT_H * (1 - math.log10(v / lo) / decades)

    pitch = max(MIN_PITCH, min(72.0, (WIDTH - LEFT - RIGHT) / len(groups)))
    width = int(math.ceil(max(WIDTH, LEFT + RIGHT + pitch * len(groups))))
    bar = min(14.0, (pitch - 14 - 2 * GAP) / len(SERIES))   # <= 14 px, air between groups
    group_w = len(SERIES) * bar + (len(SERIES) - 1) * GAP
    base = TOP + PLOT_H
    label_drop = 10 + math.sin(math.radians(40)) * FONT_W * max(len(g[1]) for g in groups)
    machine_y = base + label_drop + 18
    height = int(machine_y + 30)  # room for a machine name wrapped onto two lines

    out = ['<svg class="eaw-chart" role="img" viewBox="0 0 %d %d" width="%d" '
           'xmlns="http://www.w3.org/2000/svg" aria-label="%s">' % (width, height, width,
                                                                     escape(title))]
    out.append('<text class="title" x="%d" y="18">%s</text>' % (LEFT, escape(title)))
    lx = LEFT
    for i, (name, _) in enumerate(SERIES, 1):
        out.append('<rect class="s%d" x="%d" y="28" width="10" height="10" rx="2"/>' % (i, lx))
        out.append('<text x="%d" y="37">%s</text>' % (lx + 14, name))
        lx += 50
    out.append('<text x="%d" y="37">latency, ms (log scale: each gridline is 10&#215;)</text>'
               % (lx + 6))
    for d in range(decades + 1):
        v = lo * 10 ** d
        yy = y(v)
        out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>'
                   % ("axis" if d == 0 else "grid", LEFT, width - RIGHT, yy, yy))
        out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>' % (LEFT - 6, yy + 4,
                                                                           _tick(v)))
    runs = []  # [machine, first index, last index]
    for gi, (machine, label, tip, vals) in enumerate(groups):
        if runs and runs[-1][0] == machine:
            runs[-1][2] = gi
        else:
            runs.append([machine, gi, gi])
        gx = LEFT + gi * pitch + (pitch - group_w) / 2
        for si, (name, key) in enumerate(SERIES):
            v = vals.get(key)
            if v is None:
                continue
            x = gx + si * (bar + GAP)
            top = y(v)
            out.append('<path class="s%d col" d="%s"><title>%s: %s %s ms</title></path>'
                       % (si + 1, column_path(x, top, bar, base - top), escape(tip), name,
                          _fmt(v)))
        cx = LEFT + (gi + 0.5) * pitch
        out.append('<text x="%.1f" y="%.1f" text-anchor="end" transform="rotate(-40 %.1f %.1f)">'
                   '%s</text>' % (cx + 4, base + 12, cx + 4, base + 12, escape(label)))
    for machine, first, last in runs:
        x0, x1 = LEFT + first * pitch + 4, LEFT + (last + 1) * pitch - 4
        out.append('<line class="axis" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>'
                   % (x0, x1, machine_y - 12, machine_y - 12))
        for li, line in enumerate(_wrap(machine, x1 - x0)):
            out.append('<text class="machine" x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                       % ((x0 + x1) / 2, machine_y + 2 + 13 * li, escape(line)))
    out.append("</svg>")
    return "".join(out)
