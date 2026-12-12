#!/usr/bin/env python3
"""Validate every result file and write the results pages and the result index.

    python3 scripts/results_page.py           # write the pages and the index
    python3 scripts/results_page.py --check   # fail if a result is invalid or an output is stale

Every file under results/<machine>/<session>/ must be an embodied_schemas
BenchmarkResult whose hardware_id is its machine folder. From them:

- docs/results/README.md, the results page: charts only. For a workload swept
  over one size parameter, latency against it, as small multiples per machine;
  then one bar chart per parameter set and number format, each machine, backend
  and memory space from its newest session.
- docs/results/data.md, the data page: every result of every session in one
  table to filter and sort, built from the index.
- results/index.csv and results/index.json: the same rows, one per result file,
  for tools and language models; the result files stay the source of truth.
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import charts  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PAGE = os.path.join(ROOT, "docs", "results", "README.md")
DATA_PAGE_NAME = "data.md"   # beside the results page
INDEX_NAMES = ("index.csv", "index.json")   # in the results folder
REPO = "https://github.com/branes-ai/embodied-ai-workloads"

HEADER = """# Results

The charts below come from the result files under [`results/`]({repo}/tree/main/results), one per run, in the [embodied-ai-schemas](https://github.com/branes-ai/embodied-ai-schemas) `BenchmarkResult` format. `scripts/results_page.py` draws them, and CI fails if a chart and the files disagree. Every number, with energy, error and the run's file, is on the [data page]({data_link}).

- **Latency:** wall time per update after warm-up, in milliseconds, including any copies the memory space needs. The bar charts show the median (p50), the 99th percentile and the worst update (max); the sweep charts show the median. Both use logarithmic axes, since one chart spans two or three decades.
- **Like with like:** a bar chart holds one workload, one size and one number format, with every machine, backend and memory space from its newest session. A sweep chart holds one workload and number format, one panel per machine.
- **Hover** over a bar or a point for its values.

How to run and publish a session: [Running the workloads](../getting-started/running.md).
"""

DATA_HEADER = """# Results data

Every result of every session, one row per result file. Filter with the menus and the search box, and sort by clicking a column's header; the table scrolls sideways. The charts are on the [results page]({page_link}).
"""

DATA_FOOTER = """## For tools and language models

The same rows are in [`results/index.csv`]({repo}/blob/main/results/index.csv) and [`results/index.json`]({repo}/blob/main/results/index.json), which `scripts/results_page.py` writes from the result files, and CI checks. Each row's `file` is its result file under `results/`, the source of truth, with every field of the `BenchmarkResult`: the conditions, the compiler and flags, the commits, and the notes on the power samples.

## Columns

| Column | Meaning |
|---|---|
| `workload`, `machine`, `session` | the workload, the hardware id, and the session folder |
| `backend`, `memory_space`, `format` | where it ran and in which number format |
| the size columns (`n`, `landmarks`, ...) | the workload's parameters; empty where a workload has no such parameter |
| `p50_ms`, `p99_ms`, `max_ms`, `mean_ms` | latency per update, in milliseconds |
| `updates` | the number of timed updates |
| `energy_mj`, `power_w`, `idle_w` | energy per update above idle, and mean and idle power, where a monitor was read |
| `power_source`, `power_scope` | the monitor, and what it measures: `board`, `module` or `package` |
| `max_rel_error`, `max_abs_error` | the precision against the workload's reference, as the workload defines it |
| `commit`, `mtl5` | the commits of this repository and of MTL5 that ran |
"""

# Short names for the charts' labels; the raw data keeps the hardware ids.
MACHINES = {
    "intel_core_i7_12700k": "i7-12700K",
    "nvidia_jetson_orin_nano_8gb": "Jetson Orin Nano",
    "apple_mac_mini_m2": "Mac mini M2",
    "qualcomm_iq8275_evk": "IQ-8275 EVK",
    "arduino_ventuno_q": "Ventuno Q",
}


def load(results_dir=RESULTS):
    """[(path, result dict)] for every result file, validated; raise ValueError on the first bad one."""
    from embodied_schemas import BenchmarkResult

    out = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*", "*.json"))):
        rel = os.path.relpath(path, results_dir)
        machine, session = rel.split(os.sep)[:2]
        with open(path, encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError("%s: not JSON: %s" % (rel, e))
        try:
            # The validated values, so a coerced field (a number given as a string) renders as one.
            data = BenchmarkResult.model_validate(data).model_dump(mode="json")
        except Exception as e:
            raise ValueError("%s: not a valid BenchmarkResult:\n%s" % (rel, e))
        if data["hardware_id"] != machine:
            raise ValueError("%s: hardware_id %r is not its folder %r"
                             % (rel, data["hardware_id"], machine))
        data["_session"] = session
        out.append((rel, data))
    return out


def _param_key(params):
    """Sort parameter sets by their values, numbers as numbers (n = 64 before n = 256)."""
    return [(k, (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v)))
            for k, v in sorted(params.items())]


def _params(c):
    params = c.get("parameters") or {}
    return ", ".join("%s = %s" % (k, params[k]) for k in sorted(params)) or "no parameters"


def _sorted_params(groups):
    return sorted(groups, key=lambda p: _param_key(
        groups[p][0][1]["conditions"].get("parameters") or {}))


def _newest(rows):
    """The newest result per machine, backend, space and format (session, then time)."""
    best = {}
    for rel, r in rows:
        c = r["conditions"]
        key = (r["hardware_id"], c.get("backend") or "", c.get("memory_space") or "", r["variant"])
        if key not in best or (r["_session"], r["timestamp"]) > (best[key]["_session"],
                                                                  best[key]["timestamp"]):
            best[key] = r
    return [best[k] for k in sorted(best)]


def render_bars(workload, params, rows):
    """One bar chart per number format for one parameter set."""
    lines = []
    newest = _newest(rows)
    for fmt in sorted({r["variant"] for r in newest}):
        bars = []
        for r in newest:
            if r["variant"] != fmt:
                continue
            c = r["conditions"]
            machine = MACHINES.get(r["hardware_id"], r["hardware_id"])
            label = "%s · %s" % (c.get("backend") or "?", c.get("memory_space") or "?")
            tip = "%s · %s, %s %s (%s)" % (machine, label, workload, params, fmt)
            bars.append((machine, label, tip, r.get("latency") or {}))
        svg = charts.latency_chart("%s, %s, %s" % (workload, params, fmt), bars)
        if svg:
            lines += [svg, ""]
    return lines


# Loop budgets, for the sweep charts' reference line: (ms, label).
BUDGETS = {"eskf": (5.0, "the 5 ms budget of a 200 Hz loop")}


def _sweep_param(groups):
    """The workload's one swept parameter, if its parameter sets differ in one numeric key."""
    keys = set()
    values = set()
    for rows in groups.values():
        params = rows[0][1]["conditions"].get("parameters") or {}
        keys.add(tuple(sorted(params)))
    if len(keys) != 1 or len(next(iter(keys))) != 1:
        return None
    key = next(iter(keys))[0]
    for rows in groups.values():
        v = rows[0][1]["conditions"]["parameters"][key]
        if not isinstance(v, (int, float)) or v <= 0:
            return None
        values.add(v)
    return key if len(values) >= 3 else None


def render_sweeps(workload, groups):
    key = _sweep_param(groups)
    if not key:
        return []
    rows = [x for g in groups.values() for x in g]
    best = {}
    for rel, r in rows:
        c = r["conditions"]
        k = (r["variant"], r["hardware_id"], c.get("backend") or "", c.get("memory_space") or "",
             c["parameters"][key])
        if k not in best or (r["_session"], r["timestamp"]) > (best[k]["_session"], best[k]["timestamp"]):
            best[k] = r
    lines = []
    for fmt in sorted({k[0] for k in best}):
        # One panel per machine and device backend, each with the machine's CPU line; a
        # machine with no device backend gets one panel, its CPU line alone.
        mine = {k: r for k, r in best.items() if k[0] == fmt}
        backends = defaultdict(set)
        for (_, hw, backend, _, _) in mine:
            if backend != "cpu":
                backends[hw].add(backend)
        panels = {}
        for (_, hw, backend, space, xv), r in sorted(mine.items()):
            machine = MACHINES.get(hw, hw)
            tip = "%s · %s · %s, %s = %g (%s)" % (machine, backend, space, key, xv, fmt)
            point = (xv, r.get("latency") or {}, tip)
            if backend == "cpu":
                targets = sorted(backends[hw]) or ["cpu"]
            else:
                targets = [backend]
            for b in targets:
                p = panels.setdefault((hw, b), [machine, b, {}])
                p[2].setdefault(space, []).append(point)
        svg = charts.sweep_chart("%s, %s: latency against %s" % (workload, fmt, key), key,
                                 [tuple(panels[k]) for k in sorted(panels)], BUDGETS.get(workload))
        if svg:
            lines += [svg, ""]
    return lines


def render(results, data_link="data.md"):
    """The results page: charts only. data_link: the data page, relative to this one."""
    lines = [HEADER.format(repo=REPO, data_link=data_link)]
    if not results:
        lines.append("No sessions have been published yet.\n")
        return "\n".join(lines)

    by_workload = defaultdict(lambda: defaultdict(list))
    for rel, r in results:
        by_workload[r["model_id"]][_params(r["conditions"])].append((rel, r))

    lines += [charts.style_block(), ""]
    for workload in sorted(by_workload):
        groups = by_workload[workload]
        lines.append("## %s\n" % workload)
        sweeps = render_sweeps(workload, groups)
        if sweeps:
            lines += sweeps
        for params in _sorted_params(groups):
            lines.append("### %s\n" % params)
            lines += render_bars(workload, params, groups[params])
    return "\n".join(lines)


INDEX_FIELDS = ("workload", "machine", "session", "backend", "memory_space", "format")
INDEX_TAIL = ("p50_ms", "p99_ms", "max_ms", "mean_ms", "updates", "energy_mj", "power_w", "idle_w",
              "power_source", "power_scope", "max_rel_error", "max_abs_error", "commit", "mtl5",
              "file")


def index_rows(results):
    """One flat row per result file, sorted: the index's and the data page's rows."""
    rows = []
    for rel, r in results:
        c, lat = r["conditions"], r.get("latency") or {}
        p, prec, rep = r.get("power") or {}, r.get("precision") or {}, r.get("reproducibility") or {}
        row = {"workload": r["model_id"], "machine": r["hardware_id"], "session": r["_session"],
               "backend": c.get("backend"), "memory_space": c.get("memory_space"),
               "format": r["variant"], "parameters": dict(c.get("parameters") or {}),
               "p50_ms": lat.get("p50_ms"), "p99_ms": lat.get("p99_ms"), "max_ms": lat.get("max_ms"),
               "mean_ms": lat.get("mean_ms"), "updates": c.get("test_iterations"),
               "energy_mj": p.get("energy_per_inference_mj"), "power_w": p.get("mean_watts"),
               "idle_w": p.get("idle_watts"), "power_source": p.get("source"),
               "power_scope": p.get("scope"), "max_rel_error": prec.get("max_rel_error"),
               "max_abs_error": prec.get("max_abs_error"), "commit": rep.get("commit"),
               "mtl5": (rep.get("dependencies") or {}).get("mtl5"),
               "file": rel.replace(os.sep, "/")}
        rows.append(row)
    rows.sort(key=lambda x: (x["workload"], _param_key(x["parameters"]), x["machine"], x["session"],
                             x["backend"] or "", x["memory_space"] or "", x["format"], x["file"]))
    return rows


def _param_names(rows):
    return sorted({k for r in rows for k in r["parameters"]})


def _numeric_params(rows):
    """The parameters every row that has them gives as a number: sorted as numbers."""
    return [k for k in _param_names(rows)
            if all(isinstance(r["parameters"][k], (int, float)) and not isinstance(r["parameters"][k], bool)
                   for r in rows if k in r["parameters"])]


def render_index_csv(rows):
    import csv
    import io
    names = _param_names(rows)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(INDEX_FIELDS) + names + list(INDEX_TAIL))
    for r in rows:
        w.writerow([r[k] if r[k] is not None else "" for k in INDEX_FIELDS]
                   + [r["parameters"].get(n, "") for n in names]
                   + ["" if r[k] is None else repr(r[k]) if isinstance(r[k], float) else r[k]
                      for k in INDEX_TAIL])
    return buf.getvalue()


def render_index_json(rows):
    return json.dumps({"repository": REPO, "fields": list(INDEX_FIELDS) + ["parameters"]
                       + list(INDEX_TAIL), "rows": rows}, indent=1, sort_keys=False) + "\n"


def render_data(results, page_link="README.md"):
    """The data page: every row, in a table the reader filters and sorts. page_link: the
    results page, relative to this one."""
    rows = index_rows(results)
    names = _param_names(rows)
    lines = [DATA_HEADER.format(repo=REPO, page_link=page_link)]
    if not rows:
        lines.append("No sessions have been published yet.\n")
        return "\n".join(lines)
    payload = json.dumps({"repo": REPO, "params": names, "numeric": _numeric_params(rows),
                          "rows": rows}, separators=(",", ":"))
    # No "<" at all, so nothing in a value can close or reopen the script element
    # (</script>, <!--<script>); JSON reads \u003c back as "<".
    payload = payload.replace("<", "\\u003c")
    lines.append('<div id="eaw-data-table"></div>\n')
    lines.append('<noscript>The table needs JavaScript. The same rows are in '
                 '<a href="%s/blob/main/results/index.csv">results/index.csv</a>.</noscript>\n' % REPO)
    lines.append('<script type="application/json" id="eaw-data">%s</script>\n' % payload)
    lines.append("<script>\n%s</script>\n" % DATA_TABLE_JS)
    lines.append(DATA_FOOTER.format(repo=REPO))
    return "\n".join(lines)


# The data page's table: filters, a search box, sortable columns. Built with
# textContent only, from the JSON in the page.
DATA_TABLE_JS = r"""(function () {
  var data = JSON.parse(document.getElementById('eaw-data').textContent);
  var root = document.getElementById('eaw-data-table');
  var rows = data.rows;
  var cols = [
    {k: 'workload', h: 'workload'}, {k: 'machine', h: 'machine'}, {k: 'session', h: 'session'},
    {k: 'backend', h: 'backend'}, {k: 'memory_space', h: 'space'}, {k: 'format', h: 'format'}
  ];
  data.params.forEach(function (p) {
    cols.push({k: p, h: p, param: true, num: data.numeric.indexOf(p) >= 0});
  });
  cols = cols.concat([
    {k: 'p50_ms', h: 'p50 ms', num: true}, {k: 'p99_ms', h: 'p99 ms', num: true},
    {k: 'max_ms', h: 'max ms', num: true}, {k: 'mean_ms', h: 'mean ms', num: true},
    {k: 'updates', h: 'updates', num: true, count: true},
    {k: 'energy_mj', h: 'energy mJ', num: true}, {k: 'power_w', h: 'power W', num: true},
    {k: 'idle_w', h: 'idle W', num: true}, {k: 'power_source', h: 'power source'},
    {k: 'power_scope', h: 'power scope'}, {k: 'max_rel_error', h: 'rel. error', num: true},
    {k: 'max_abs_error', h: 'abs. error', num: true}, {k: 'commit', h: 'commit', short: true},
    {k: 'mtl5', h: 'mtl5', short: true}, {k: 'file', h: 'file', link: true}
  ]);
  function val(r, c) { return c.param ? r.parameters[c.k] : r[c.k]; }
  function fmt(v, c) {
    if (v === null || v === undefined || v === '') return '–';
    if (c.short) return String(v).slice(0, 7);
    if (c.num && typeof v === 'number' && !c.param && !c.count) {  // latency, energy, error: 3 digits
      if (v === 0) return '0';
      var a = Math.abs(v);
      return (a >= 1e4 || a < 1e-3) ? v.toExponential(2) : String(Number(v.toPrecision(3)));
    }
    return String(v);
  }
  var filters = {}, query = '', sortCol = null, sortDir = 1;
  var bar = document.createElement('div');
  bar.style.cssText = 'display:flex;flex-wrap:wrap;gap:.5rem 1rem;align-items:end;margin:1rem 0';
  ['workload', 'machine', 'backend', 'memory_space', 'format', 'session'].forEach(function (k) {
    var label = document.createElement('label');
    label.style.cssText = 'display:flex;flex-direction:column;font-size:.8rem';
    label.appendChild(document.createTextNode(k === 'memory_space' ? 'space' : k));
    var sel = document.createElement('select');
    var all = document.createElement('option'); all.value = ''; all.textContent = 'all';
    sel.appendChild(all);
    Array.from(new Set(rows.map(function (r) { return r[k]; }))).sort().forEach(function (v) {
      var o = document.createElement('option'); o.value = v; o.textContent = v; sel.appendChild(o);
    });
    sel.addEventListener('change', function () { filters[k] = sel.value; draw(); });
    label.appendChild(sel); bar.appendChild(label);
  });
  var search = document.createElement('input');
  search.type = 'search'; search.placeholder = 'search'; search.setAttribute('aria-label', 'search the rows');
  search.addEventListener('input', function () { query = search.value.toLowerCase(); draw(); });
  bar.appendChild(search);
  var count = document.createElement('span'); count.style.fontSize = '.8rem'; bar.appendChild(count);
  root.appendChild(bar);
  var wrap = document.createElement('div'); wrap.style.overflowX = 'auto';
  var table = document.createElement('table');
  table.style.cssText = 'font-size:.8rem;white-space:nowrap;margin:0';
  var thead = document.createElement('thead'), tr = document.createElement('tr');
  cols.forEach(function (c) {
    var th = document.createElement('th'); th.scope = 'col'; th.style.padding = '.25rem .6rem';
    var b = document.createElement('button'); b.type = 'button'; b.textContent = c.h;
    b.style.cssText = 'all:unset;cursor:pointer;font-weight:600;white-space:nowrap';
    b.addEventListener('click', function () {
      sortDir = sortCol === c ? -sortDir : 1; sortCol = c; draw();
    });
    th.appendChild(b); tr.appendChild(th); c.th = th;
  });
  thead.appendChild(tr); table.appendChild(thead);
  var tbody = document.createElement('tbody'); table.appendChild(tbody);
  wrap.appendChild(table); root.appendChild(wrap);
  function draw() {
    var shown = rows.filter(function (r) {
      for (var k in filters) if (filters[k] && String(r[k]) !== filters[k]) return false;
      if (!query) return true;
      return cols.some(function (c) { return String(val(r, c)).toLowerCase().indexOf(query) >= 0; });
    });
    if (sortCol) {
      shown = shown.slice().sort(function (a, b) {
        var x = val(a, sortCol), y = val(b, sortCol);
        if (x === null || x === undefined) return 1;
        if (y === null || y === undefined) return -1;
        return (sortCol.num ? x - y : String(x).localeCompare(String(y))) * sortDir;
      });
    }
    cols.forEach(function (c) {
      c.th.setAttribute('aria-sort', c === sortCol ? (sortDir > 0 ? 'ascending' : 'descending') : 'none');
    });
    tbody.textContent = '';
    shown.forEach(function (r) {
      var tr = document.createElement('tr');
      cols.forEach(function (c) {
        var td = document.createElement('td');
        td.style.padding = '.25rem .6rem';
        if (c.num) td.style.textAlign = 'right';
        if (c.short && r[c.k]) td.title = r[c.k];
        if (c.link) {
          var a = document.createElement('a'); a.href = data.repo + '/blob/main/results/' + r.file;
          a.textContent = 'json'; a.title = r.file; td.appendChild(a);
        } else {
          td.textContent = fmt(val(r, c), c);
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    count.textContent = shown.length + ' of ' + rows.length + ' results';
  }
  draw();
})();
"""


def outputs(results, page, data_page, index_dir):
    """{path: text} for every file the script writes."""
    rows = index_rows(results)

    def link(src, dst):
        return os.path.relpath(os.path.abspath(dst), os.path.dirname(os.path.abspath(src))).replace(os.sep, "/")

    return {page: render(results, link(page, data_page)),
            data_page: render_data(results, link(data_page, page)),
            os.path.join(index_dir, INDEX_NAMES[0]): render_index_csv(rows),
            os.path.join(index_dir, INDEX_NAMES[1]): render_index_json(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="fail if a result is invalid or an output is not up to date")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--page", default=PAGE)
    ap.add_argument("--data-page", help="default: data.md beside --page")
    ap.add_argument("--index-dir", help="default: the --results folder")
    args = ap.parse_args(argv)
    data_page = args.data_page or os.path.join(os.path.dirname(args.page), DATA_PAGE_NAME)
    index_dir = args.index_dir or args.results
    try:
        results = load(args.results)
    except ValueError as e:
        print("results_page: %s" % e, file=sys.stderr)
        return 1
    # realpath: two names for one file (a symlinked folder) are one output.
    paths = [os.path.normcase(os.path.realpath(p)) for p in
             (args.page, data_page) + tuple(os.path.join(index_dir, n) for n in INDEX_NAMES)]
    if len(set(paths)) != len(paths):
        print("results_page: two outputs share a path (--page, --data-page, --index-dir); "
              "give each its own", file=sys.stderr)
        return 2
    files = outputs(results, args.page, data_page, index_dir)
    if args.check:
        stale = []
        for path, text in files.items():
            try:
                with open(path, encoding="utf-8", newline="") as f:
                    current = f.read()
            except OSError:
                current = None
            if current != text:
                stale.append(os.path.relpath(path, ROOT))
        if stale:
            print("results_page: not up to date: %s; run python3 scripts/results_page.py"
                  % ", ".join(stale), file=sys.stderr)
            return 1
        print("results_page: %d results, pages and index up to date" % len(results))
        return 0
    for path, text in files.items():
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    print("results_page: %d results -> %s" % (
        len(results), ", ".join(os.path.relpath(p, ROOT) for p in files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
