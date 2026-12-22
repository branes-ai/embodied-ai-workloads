"""The summary figure at the top of each operator class's summary page (issue #72).

For a stage of the ISR pipeline (ESKF, MSCKF, tracking, MPC): each f32 run configuration
of each machine is one point. Up is the largest size it holds within its budget (p99 at
most the budget, every smaller size tested held too); right is the power that takes at the
stage's rate, above idle. The budget is a share of the stage's period. The pipeline
definition in embodied-ai-schemas gives each stage its share, since an operator does not
have the machine to itself, and a selector offers 100%, 50%, 25% and 10% for comparison.
The ISR drone's own size is the line below which a configuration cannot run the mission's
problem. Each machine's best configurations, its Pareto front among the viable points,
are drawn large; the rest are small and faint.

For GEMM: up is the throughput at the largest size, right the energy per FLOP, against
lines of what a network needs per second at 60 frames per second when it gets the
detection stage's share of the frame.

A machine with no power reading is drawn at a stand-in power (STANDIN): a TDP, or a board's
peak measured power, which errs high.
"""

import math
from html import escape

import charts

# A stage of the ISR pipeline, by workload: its pipeline stage, the swept size, the
# parameters every point shares, the parameter that names a configuration's method, and
# the size's name on the axis.
STAGES = {
    "eskf": {"stage": "imu", "size": "landmarks", "fixed": {}, "split": None,
             "title": "ESKF", "noun": "landmarks",
             "meaning": "The size is the number of landmarks the filter updates from each step: "
                        "more landmarks, a better-anchored state, at 3 measurement rows each."},
    "msckf": {"stage": "vio", "size": "features", "fixed": {"window": 10}, "split": "eliminate",
              "title": "MSCKF", "noun": "features", "axis_note": " (window 10)",
              "meaning": "The size is the number of tracked image features each camera frame "
                         "updates the window of 10 poses from: more features, a better pose."},
    "mtt": {"stage": "track", "size": "targets", "fixed": {}, "split": "batch",
            "title": "Tracking", "noun": "targets",
            "meaning": "The size is the number of targets tracked at once, each with its own "
                       "filter, gated and associated against every detection of the frame."},
    "mpc": {"stage": "control", "size": "horizon", "fixed": {}, "split": "method",
            "title": "MPC step", "noun": "horizon",
            "meaning": "The size is the horizon N, how far ahead the controller plans: N stages "
                       "of 10 ms, so N = 20 is 0.2 s ahead and N = 500 is 5 s. The largest "
                       "horizon held is how far ahead a machine can plan while replanning every "
                       "period. Read it as headroom, not as a horizon a vehicle needs: past a few "
                       "seconds a linearized model gains little from looking further. A "
                       "machine that holds 500 where the drone needs 20 holds 25 times its "
                       "horizon: with riccati, whose work grows as N, that is about 25 times "
                       "the work; with condensed, whose work grows as N³, far more. The controller is unconstrained; one that "
                       "enforces actuator limits adds iterations to every step, so this is an "
                       "upper bound for constrained MPC."},
}
DNN_STAGE = "detect"   # the stage whose share the GEMM demand lines take
DNN_HZ = 60
# Per-frame multiply-accumulates (torchvision's model tables), 2 FLOP each.
DNN = (("MobileNetV2", 0.30), ("ResNet-50 (YOLOv8n at 640 is 6% more)", 4.09),
       ("ViT-B/16", 17.56), ("ViT-L/16", 61.55))
SHARES = (1.0, 0.5, 0.25, 0.1)   # the selector's fixed choices, after the pipeline's own
MIN_SIZES = 3   # a configuration swept at fewer sizes is a spot check, not a sweep
FORMAT = "f32"

# Each machine's colour slot and marker shape, fixed so that a chart without a machine
# never repaints the rest (dataviz palette slots blue, orange, magenta, green, aqua: the
# five of the eight with the widest all-pairs separation, ΔE 11.6; shape is the second
# encoding that carries identity where two colours are close).
MARKS = {"i7-12700K": ("m1", "circle"), "Ventuno Q": ("m2", "tri"),
         "Mac mini M2": ("m3", "diamond"), "Jetson Orin Nano": ("m4", "square"),
         "IQ-8275 EVK": ("m5", "tridown")}
OTHER_MARK = ("m0", "circle")
# A machine without a power reading, at a stand-in power that errs high.
STANDIN = {
    "IQ-8275 EVK": (16.0, "16 W, the Ventuno Q's peak measured board power with the same "
                          "SoC (QCS8275): Qualcomm publishes no TDP"),
    "i7-12700K": (125.0, "125 W, the i7-12700K's TDP (processor base power)"),
}

W, H = charts.WIDTH, 440
HIT_R = 10   # a point's hover radius; points of a machine closer than this share a marker
L, R, T, B = 70, 16, 82, 50

STYLE = (
    ".eaw-pareto{--m0:#8a8a8a;--m1:#257de0;--m2:#f47230;--m3:#ee7fac;--m4:#008a17;--m5:#00b894}"
    ":root[data-theme='dark'] .eaw-pareto{--m1:#338ced;--m2:#e76624;--m3:#e24d8b;--m4:#0aac23;"
    "--m5:#00a888}"
    + "".join(".eaw-pareto .m%d{--mc:var(--m%d)}" % (i, i) for i in range(6)) +
    ".eaw-pareto .front{fill:var(--mc);stroke:var(--surface);stroke-width:1.5}"
    ".eaw-pareto .dom{fill:none;stroke:var(--mc);stroke-width:1.2;opacity:.45}"
    ".eaw-pareto .standin{fill:var(--surface);stroke:var(--mc);stroke-width:2;"
    "stroke-dasharray:3 2;opacity:1}"
    ".eaw-pareto .frontline{fill:none;stroke:var(--mc);stroke-width:2;opacity:.55}"
    ".eaw-pareto .hit{fill:transparent}"
    ".eaw-pareto .nonviable{fill:var(--ink2);opacity:.08}"
    ".eaw-pareto .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}"
    ".eaw-pareto .ref{stroke:var(--c2);stroke-width:1.5}"
    ".eaw-pareto .capmark{fill:none;stroke:var(--ink);stroke-width:1.5}"
    ".eaw-pareto text.leg{fill:var(--ink)}"
    ".eaw-pareto text.cut{fill:var(--ink);font-style:italic}"
    ".eaw-pareto text.reflab{fill:var(--ink)}"
    # The selector: without :has() the pipeline's share (v0) stays shown.
    ".eaw-share .eaw-v{display:none}.eaw-share .eaw-v.v0{display:block}"
    ".eaw-share:has(input:checked:not(.r0)) .eaw-v.v0{display:none}"
    + "".join(".eaw-share:has(input.r%d:checked) .eaw-v.v%d{display:block}" % (i, i)
              for i in range(1, 6)) +
    ".eaw-share .eaw-pick{display:none}"   # the buttons need :has(); without it, only v0
    "@supports selector(:has(a)){.eaw-share .eaw-pick{display:flex;flex-wrap:wrap;"
    "gap:4px 14px;margin:0 0 6px;font-size:13px}}.eaw-share .eaw-pick label{cursor:pointer;white-space:nowrap}"
    ".eaw-share table{font-size:13px;margin-top:4px}"
)


def mark(machine):
    return MARKS.get(machine, OTHER_MARK)


def _marker(shape, x, y, r, cls):
    if shape == "circle":
        return '<circle class="%s" cx="%.1f" cy="%.1f" r="%.1f"/>' % (cls, x, y, r)
    if shape == "square":
        return '<rect class="%s" x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>' % (
            cls, x - r * .9, y - r * .9, r * 1.8, r * 1.8)
    if shape == "diamond":
        d = r * 1.25
        return '<path class="%s" d="M%.1f %.1fl%.1f %.1fl%.1f %.1fl%.1f %.1fz"/>' % (
            cls, x, y - d, d, d, -d, d, -d, -d)
    k = 1.0 if shape == "tri" else -1.0
    return '<path class="%s" d="M%.1f %.1fL%.1f %.1fL%.1f %.1fz"/>' % (
        cls, x, y - k * r * 1.3, x + r * 1.2, y + k * r * .8, x - r * 1.2, y + k * r * .8)


def choices(stage_share):
    """The selector's budgets as (share, label), the pipeline's own first; a fixed choice
    equal to it is folded into it."""
    out = []
    if stage_share is not None:
        out.append((stage_share, "%s, the pipeline's share" % _pct(stage_share)))
    out += [(s, _pct(s)) for s in SHARES if stage_share is None or abs(s - stage_share) > 1e-9]
    return out


def _pct(f):
    return "%g%%" % (f * 100)


def configurations(workload, results, rp, fixed=None, split=None, size_key=None,
                   admissible=None):
    """{(machine name, configuration): {size: newest f32 result}}, of the runs `admissible`
    accepts (all, if None). A power mode is part of the configuration, so a sweep never
    mixes modes."""
    by = {}
    for _, r in results:
        if r["model_id"] != workload or r.get("variant") != FORMAT:
            continue
        if admissible is not None and not admissible(r):
            continue
        if rp.is_ceiling(r):   # a vendor ceiling is a bound, not a run of the workload
            continue
        p = r["conditions"].get("parameters") or {}
        if any(p.get(k) != v for k, v in (fixed or {}).items()) or p.get(size_key) is None:
            continue
        c = r["conditions"]
        backend = c.get("backend") or ""
        name = rp.machine_name(rp._machine(r))
        cfg = ("cpu " + rp._config(r)) if backend == "cpu" else "%s · %s" % (
            backend, c.get("memory_space"))
        if " (" in name:   # a power mode or fixed clocks: the same machine, another setting
            name, mode = name.split(" (", 1)
            cfg += ", " + mode.rstrip(")")
        if split:
            cfg += ", " + str(p.get(split))
        if c.get("power_mode"):
            cfg += ", " + str(c["power_mode"])
        k = (name, cfg, p[size_key])
        if k not in by or (r["_session"], r["timestamp"]) > (by[k]["_session"], by[k]["timestamp"]):
            by[k] = r
    out = {}
    for (name, cfg, size), r in by.items():
        out.setdefault((name, cfg), {})[size] = r
    return out


def held(runs, budget_ms):
    """The largest size whose p99 is within the budget, every smaller size tested held
    too; None when the smallest misses."""
    best = None
    for s in sorted(runs):
        p99 = runs[s]["latency"].get("p99_ms")
        if p99 is None or p99 > budget_ms:
            break
        best = s
    return best


def admissible(workload, rp):
    """The ISR pipeline's rule for which of a stage's runs it could fly (results_page's
    PIPELINES), or None: the figure ranks only configurations the pipeline would use."""
    key = STAGES[workload]["stage"]
    for pipe in rp.PIPELINES:
        for stage in pipe["stages"]:
            if stage["key"] == key:
                return stage.get("admissible")
    return None


def stage_points(workload, results, rp, rate_hz, share):
    """One point per admissible configuration swept at MIN_SIZES or more: its largest
    size held within share x period, and its power at the rate (or a stand-in)."""
    st = STAGES[workload]
    budget = share * 1000.0 / rate_hz
    pts = []
    for (name, cfg), runs in sorted(configurations(workload, results, rp, st["fixed"],
                                                   st["split"], st["size"],
                                                   admissible(workload, rp)).items()):
        if len(runs) < MIN_SIZES:
            continue
        best = held(runs, budget)
        if best is None:
            pts.append({"machine": name, "cfg": cfg, "size": None, "w": None})
            continue
        mj = rp._charted(runs[best])
        watts = mj * rate_hz / 1000.0 if mj else None
        standin = not watts and name in STANDIN
        pts.append({"machine": name, "cfg": cfg, "size": best, "top": best == max(runs),
                    "w": STANDIN[name][0] if standin else watts, "standin": standin,
                    "p99": runs[best]["latency"]["p99_ms"]})
    return pts


def gemm_points(results, rp):
    """One point per GEMM configuration: its throughput at its largest n (2n³ / p50) and
    its energy per FLOP, above idle, in pJ."""
    pts = []
    for (name, cfg), runs in sorted(configurations("gemm", results, rp, size_key="n").items()):
        if len(runs) < MIN_SIZES:
            continue
        n = max(runs)
        r = runs[n]
        p50 = r["latency"].get("p50_ms")
        if not p50:
            continue
        flop = 2.0 * n ** 3
        gflops = flop / (p50 * 1e-3) / 1e9
        # Energy per FLOP from the run's own energy per update above idle, which the power
        # was averaged into over the timed window; a stand-in power over the throughput.
        mj = rp._charted(r)
        standin = not (mj and mj > 0) and name in STANDIN
        if standin:
            pj = STANDIN[name][0] / gflops * 1000.0
        else:
            pj = mj * 1e9 / flop if mj and mj > 0 else None
        pts.append({"machine": name, "cfg": "%s, n = %d" % (cfg, n), "size": gflops,
                    "w": pj, "top": False,
                    "standin": standin, "p99": r["latency"].get("p99_ms")})
    return pts


def front(pts, viable=None):
    """Mark each machine's Pareto front (a larger size, less power) among its viable
    points, the ones at or above `viable`. Configurations tied in both are all on it."""
    def dominates(q, p):   # a tie in both dominates neither: both stay on the front
        return (q["size"] >= p["size"] and q["w"] <= p["w"]
                and (q["size"] > p["size"] or q["w"] < p["w"]))

    drawn = [p for p in pts if p["size"] and p["w"]]
    for p in pts:
        p["front"] = (p in drawn and (viable is None or p["size"] >= viable)
                      and not any(q is not p and q["machine"] == p["machine"]
                                  and (viable is None or q["size"] >= viable) and dominates(q, p)
                                  for q in drawn))
    return pts


def _range(values):
    lo, hi = min(values), max(values)
    return 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi * 1.0001))


def chart(title, sub, pts, ylabel, xlabel, yr, xr, cut=None, cut_text=None, refs=(),
          yfmt=charts._tick, unit="W", empty=None):
    """An SVG of the points on log-log axes yr (up) and xr (right). The axes are passed
    in, so that every budget of a selector draws on the same ones."""
    has_miss = any(not p["size"] for p in pts)
    drawn = [p for p in pts if p["size"] and p["w"]]
    pw, ph = W - L - R, H - T - B - (18 if has_miss else 0)
    (y0, y1), (x0, x1) = yr, xr
    px = lambda v: L + (math.log10(v) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) * pw
    py = lambda v: T + ph - (math.log10(v) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) * ph
    o = ['<svg class="eaw-chart eaw-pareto" role="img" viewBox="0 0 %d %d" width="%d" height="%d">'
         % (W, H, W, H), "<title>%s</title>" % escape(title),
         '<text class="title" x="0" y="16">%s</text>' % escape(title),
         '<text x="0" y="34">%s</text>' % escape(sub)]
    lx = 0
    for m in sorted({p["machine"] for p in pts}, key=lambda m: (m not in MARKS, list(MARKS).index(m) if m in MARKS else 0, m)):
        slot, shape = mark(m)
        o.append('<g class="%s">%s</g>' % (slot, _marker(shape, lx + 6, 55, 5, "front")))
        o.append('<text class="leg" x="%d" y="59">%s</text>' % (lx + 16, escape(m)))
        lx += 26 + int(len(m) * charts.FONT_W)
    if cut:
        yc = py(cut)
        o.append('<rect class="nonviable" x="%d" y="%.1f" width="%d" height="%.1f"/>'
                 % (L, yc, pw, T + ph - yc))
    d = y0
    while d <= y1 * 1.001:
        y = py(d)
        o.append('<line class="grid" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (L, L + pw, y, y))
        o.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>' % (L - 6, y + 4, yfmt(d)))
        d *= 10
    d = x0
    while d <= x1 * 1.001:
        x = px(d)
        o.append('<line class="grid" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>' % (x, x, T, T + ph))
        o.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text>'
                 % (x, T + ph + 16, charts._tick(d)))
        d *= 10
    o.append('<text x="%d" y="%d" text-anchor="middle">%s</text>'
             % (L + pw // 2, T + ph + 34, escape(xlabel)))
    o.append('<text transform="translate(14 %d) rotate(-90)" text-anchor="middle">%s</text>'
             % (T + ph // 2, escape(ylabel)))
    if cut:
        o.append('<line class="budget" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (L, L + pw, yc, yc))
        o.append('<text class="cut" x="%d" y="%.1f">%s</text>' % (L + 6, yc + 14, escape(cut_text)))
    for v, lab in refs:
        yr_ = py(v)
        o.append('<line class="ref" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (L, L + pw, yr_, yr_))
        o.append('<text class="reflab" x="%d" y="%.1f" text-anchor="end">%s</text>'
                 % (L + pw - 4, yr_ - 4, escape(lab)))
    if not drawn and empty:
        o.append('<text class="cut" x="%d" y="%d">%s</text>' % (L + 12, T + 24, escape(empty)))
    if has_miss:
        o.append('<text x="%d" y="%d">Configurations that miss the budget at every size '
                 'tested are not drawn.</text>' % (L, H - 4))
    for m in sorted({p["machine"] for p in drawn}):
        fr = sorted([p for p in drawn if p["front"] and p["machine"] == m], key=lambda p: p["size"])
        if len(fr) > 1:
            o.append('<polyline class="frontline %s" points="%s"/>' % (mark(m)[0], " ".join(
                "%.1f,%.1f" % (px(p["w"]), py(p["size"])) for p in fr)))
    # Points of a machine whose hit areas would overlap share one marker, at the first
    # one's place, so every configuration's tooltip is reachable.
    groups = []
    for p in sorted(drawn, key=lambda q: (q["machine"], not q["front"], q["cfg"])):
        x, y = px(p["w"]), py(p["size"])
        for g in groups:
            if g[0] == p["machine"] and math.hypot(g[1] - x, g[2] - y) < HIT_R:
                g[3].append(p)
                break
        else:
            groups.append((p["machine"], x, y, [p]))
    groups = {(g[0], g[1], g[2]): g[3] for g in groups}

    def claim(p):   # one configuration's line of the tooltip, with its own provenance
        size = str(p["size"]) if isinstance(p["size"], int) else yfmt(p["size"])
        if p.get("standin"):
            power = "%.3g %s, a stand-in: %s" % (p["w"], unit, STANDIN[p["machine"]][1])
        else:
            power = "%.3g %s above idle" % (p["w"], unit)
        return "%s: %s%s; %s; %s" % (
            p["cfg"], size, " (not limited by the budget: the largest size that ran)"
            if p.get("top") else "", power, "best" if p["front"] else "not best")

    for same in sorted(groups.values(), key=lambda g: any(q["front"] for q in g)):
        same = sorted(same, key=lambda q: (not q["front"], q["cfg"]))
        p = same[0]
        slot, shape = mark(p["machine"])
        x, y = px(p["w"]), py(p["size"])   # the first one's place
        tip = "%s, %s" % (p["machine"], claim(p)) if len(same) == 1 else "%s: %s" % (
            p["machine"], " | ".join(claim(q) for q in same))
        front_ = any(q["front"] for q in same)
        # A stand-in style only when every configuration there is a stand-in.
        cls = ("front" if front_ else "dom") + (" standin" if all(q.get("standin") for q in same) else "")
        k = 1.0 if front_ else 0.7   # every point the budget did not limit, smaller off the front
        cap = ('<path class="capmark" d="M%.1f %.1f l%.1f %.1f l%.1f %.1f"/>'
               % (x - 4 * k, y - 10 * k, 4 * k, -6 * k, 4 * k, 6 * k)
               if any(q.get("top") for q in same) else "")
        o.append('<g class="pt %s">%s%s<circle class="hit" cx="%.1f" cy="%.1f" r="%d"/>'
                 '<title>%s</title></g>' % (slot, _marker(shape, x, y, 5.5 if front_ else 3.5, cls),
                                            cap, x, y, HIT_R, escape(tip)))
    o.append("</svg>")
    return "".join(o)


def table(pts, head, fmt, unit="W above idle"):
    """The front's points as a table, the machine holding the most first: the text view
    of the chart."""
    rows = [p for p in pts if p["front"]]
    if not rows:
        return ""
    top = {}
    for p in rows:
        top[p["machine"]] = max(top.get(p["machine"], 0), p["size"])
    rows.sort(key=lambda p: (-top[p["machine"]], p["machine"], -p["size"]))
    body = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        escape(p["machine"]), escape(p["cfg"]), fmt(p),
        "%.3g%s" % (p["w"], " (stand-in)" if p.get("standin") else "")) for p in rows)
    return ("<table><thead><tr><th>Machine</th><th>Best configurations</th><th>%s</th>"
            "<th>%s</th></tr></thead><tbody>%s</tbody></table>" % (escape(head), escape(unit), body))


def every_point(pts, head, fmt, unit="W above idle"):
    """Every plotted configuration, best or not, as a collapsed table: the chart's
    tooltips in a form keyboards and screen readers reach."""
    rows = sorted((p for p in pts if p["size"] and p["w"]),
                  key=lambda p: (p["machine"], -p["size"], p["w"], p["cfg"]))
    if not rows:
        return ""
    body = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        escape(p["machine"]), escape(p["cfg"]), fmt(p),
        "%.3g%s" % (p["w"], " (stand-in)" if p.get("standin") else ""),
        "best" if p["front"] else "") for p in rows)
    return ("<details><summary>Every configuration plotted (%d)</summary><table><thead><tr>"
            "<th>Machine</th><th>Configuration</th><th>%s</th><th>%s</th><th></th></tr></thead>"
            "<tbody>%s</tbody></table></details>" % (len(rows), escape(head), escape(unit), body))


def _selector(fid, variants):
    """The budgets' radio buttons and one block per budget, as one raw HTML block."""
    picks = "".join(
        '<label><input type="radio" class="r%d" name="%s"%s> %s</label>'
        % (i, fid, " checked" if i == 0 else "", escape(lab)) for i, (lab, _) in enumerate(variants))
    blocks = "".join('<div class="eaw-v v%d">%s</div>' % (i, body)
                     for i, (_, body) in enumerate(variants))
    html = ('<div class="eaw-figure eaw-share"><div class="eaw-pick" role="radiogroup" '
            'aria-label="the budget">Budget: %s</div>%s</div>' % (picks, blocks))
    assert "\n" not in html, "a line break could end the figure's HTML block"
    return html


def _rate_text(hz):
    return "%g kHz" % (hz / 1000) if hz >= 1000 else "%g Hz" % hz


def stage_figure(workload, results, rp, pipeline):
    """The figure for a pipeline stage's workload: a chart and its table per budget.
    None when no configuration is swept at MIN_SIZES or more."""
    st = STAGES[workload]
    stage = pipeline.stage(st["stage"])
    rate, isr = stage.rate_hz, (stage.parameters or {}).get(st["size"])
    variants, all_pts = [], []
    for share, label in choices(stage.share):
        pts = front(stage_points(workload, results, rp, rate, share), isr)
        all_pts.append((share, label, pts))
    drawn = [p for _, _, pts in all_pts for p in pts if p["size"] and p["w"]]
    if not drawn:
        return None
    yr = _range([p["size"] for p in drawn] + ([isr] if isr else []))
    xr = _range([p["w"] for p in drawn])
    noun = st["noun"]
    for share, label, pts in all_pts:
        budget = share * 1000.0 / rate
        title = "%s: the largest problem each machine runs at %s within %s of the period" % (
            st["title"], _rate_text(rate), _pct(share))
        sub = ("Budget %s ms of %s ms. Up: a larger problem. Left: less power. Large: each "
               "machine's best. ^: not limited by the budget." % ("%.3g" % budget, "%g" % (1000.0 / rate)))
        svg = chart(title, sub, pts, "largest %s%s held (log)" % (noun, st.get("axis_note", "")),
                    "power at %s, W (log), lower is better" % _rate_text(rate), yr, xr, cut=isr,
                    cut_text="not viable below: the ISR drone's %s %s" % (isr, noun),
                    empty="No configuration holds a size within %s ms." % ("%.3g" % budget))
        fmt = lambda p: ("%d, the largest run" if p.get("top") else "%d") % p["size"]
        body = (svg + table(pts, "Largest %s held" % noun, fmt)
                + every_point(pts, "Largest %s held" % noun, fmt))
        variants.append((label, body))
    return _selector("share-" + workload, variants)


def gemm_figure(results, rp, pipeline):
    """The GEMM figure: throughput against DNN demand at 60 Hz, the lines raised to the
    detection stage's share of the frame and the selector's."""
    pts = front(gemm_points(results, rp))
    drawn = [p for p in pts if p["size"] and p["w"]]
    if not drawn:
        return None
    share = pipeline.stage(DNN_STAGE).share
    opts = choices(share)
    refs_by = [[(2 * gmac * DNN_HZ / s, "%s @ %d Hz" % (n, DNN_HZ)) for n, gmac in DNN]
               for s, _ in opts]
    yr = _range([p["size"] for p in drawn] + [v for refs in refs_by for v, _ in refs])
    xr = _range([p["w"] for p in drawn])
    gf = lambda v: ("%g T" % (v / 1000)) if v >= 1000 else charts._tick(v)
    variants = []
    for (s, label), refs in zip(opts, refs_by):
        title = "GEMM: sustained f32 throughput against DNN demand at %d Hz, in %s of the frame" % (
            DNN_HZ, _pct(s))
        sub = ("Each configuration at its largest n. Lines: what a network needs per second "
               "to run in %s ms of each %.3g ms frame." % ("%.3g" % (s * 1000.0 / DNN_HZ), 1000.0 / DNN_HZ))
        svg = chart(title, sub, pts, "sustained GFLOP/s, f32 (log)",
                    "energy per FLOP, pJ (log), lower is better", yr, xr, refs=refs, yfmt=gf,
                    unit="pJ/FLOP")
        fmt = lambda p: "{:,.0f}".format(p["size"])
        demand = "<p>Demand in %s ms of each frame: %s.</p>" % ("%.3g" % (s * 1000.0 / DNN_HZ), "; ".join(
            "%s, %s GFLOP/s" % (escape(n.split(" (")[0]), "{:,.0f}".format(v))
            for (v, _), (n, _) in zip(refs, DNN)))
        variants.append((label, svg + demand + table(pts, "GFLOP/s", fmt, unit="pJ/FLOP")
                         + every_point(pts, "GFLOP/s", fmt, unit="pJ/FLOP")))
    return _selector("share-gemm", variants)


def _admissible_note(workload, rp):
    for pipe in rp.PIPELINES:
        for stage in pipe["stages"]:
            if stage["key"] == STAGES[workload]["stage"] and stage.get("admissible_text"):
                return "Only configurations the pipeline could fly are drawn: %s. " % (
                    stage["admissible_text"])
    return ""


def notes(workload, pipeline, rp):
    """The Markdown under the figure: what it shows and how to read it."""
    if workload == "gemm":
        share = pipeline.stage(DNN_STAGE).share
        return [
            "Each point is one run configuration of a machine, at its largest size n: up is "
            "the throughput it sustained (2n³ over the median latency), left the energy per "
            "FLOP above idle. Each machine has a colour and a shape; its best configurations, "
            "the ones no other of its configurations beats on both, are large and filled, and "
            "the rest are small and faint.",
            "",
            "The lines are what a network needs per second at %d frames per second: its "
            "multiply-accumulates per frame (torchvision's model tables), 2 FLOP each, over the "
            "part of the frame it gets. The ISR pipeline gives detection %s of the machine "
            "(embodied-ai-schemas' `isr_quadrotor`, its other stages take the rest), so a "
            "network has %s of each frame; the selector shows other shares. A network does not "
            "run at GEMM's rate, and NPUs run networks in int8 or fp16, which these runs do not "
            "measure: the lines are demand, not a forecast." % (
                DNN_HZ, _pct(share), _pct(share)),
            "",
            _standin_note(), ""]
    st = STAGES[workload]
    stage = pipeline.stage(st["stage"])
    period = 1000.0 / stage.rate_hz
    return [
        "Each point is one f32 run configuration of a machine: up is the largest %s it holds "
        "within the budget (its p99 latency at most the budget, and every smaller size tested "
        "held too), left the power that takes at %s, above idle. %s The dashed line is the "
        "ISR drone's own size: below it a configuration cannot run the mission's problem. "
        "Each machine has a colour and a shape; its best viable configurations, the ones no "
        "other of its configurations beats on both, are large and filled, and the rest small "
        "and faint." % (st["noun"], _rate_text(stage.rate_hz), st["meaning"]),
        "",
        "**The budget is a share of the period, not all of it:** the operator shares the "
        "machine with the pipeline's other stages (estimation, detection, tracking, mapping, "
        "control, and the camera front end). The ISR pipeline (embodied-ai-schemas' "
        "`isr_quadrotor`) gives this stage %s of its %g ms period, %.3g ms; the selector "
        "shows 100%% (the machine to itself) and smaller shares. A time share still assumes "
        "the other stages leave the machine idle in their own slices; running them at once "
        "also contends for the caches, the memory bandwidth and the power budget, which only "
        "a concurrent run of the pipeline measures." % (_pct(stage.share), period,
                                                        stage.share * period),
        "",
        "%s"
        "A caret (^) marks a point the budget did not limit: the next size was not run, "
        "because it is above the workload's limit, failed in f32, or was not in the sweep. "
        "Configurations swept at fewer than %d sizes are left out. Power scopes differ by "
        "machine (package, module, board)." % (_admissible_note(workload, rp), MIN_SIZES),
        "",
        _standin_note(), ""]


def _standin_note():
    return ("A machine without a power reading is drawn at a stand-in power, hollow and "
            "dashed: " + "; ".join("the %s at %s" % (m, t) for m, (_, t) in STANDIN.items()) +
            ". A stand-in is a whole-chip or whole-board figure, not power above idle, so it "
            "errs high.")


def figure(workload, results, rp, pipeline):
    """The summary figure for a workload, or None (no figure for it, or no sweep)."""
    if workload == "gemm":
        return gemm_figure(results, rp, pipeline)
    if workload in STAGES:
        return stage_figure(workload, results, rp, pipeline)
    return None
