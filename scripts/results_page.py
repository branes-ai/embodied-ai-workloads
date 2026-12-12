#!/usr/bin/env python3
"""Validate every result file and write the results page.

    python3 scripts/results_page.py           # write docs/results/README.md
    python3 scripts/results_page.py --check   # fail if a result is invalid or the page is stale

Every file under results/<machine>/<session>/ must be an embodied_schemas
BenchmarkResult whose hardware_id is its machine folder. The page has one
section per workload, and in it one table per parameter set: a row per
machine, session, backend, memory space and number format.
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PAGE = os.path.join(ROOT, "docs", "results", "README.md")
REPO = "https://github.com/branes-ai/embodied-ai-workloads"

HEADER = """# Results

Every number on this page comes from a result file under [`results/`]({repo}/tree/main/results), one per run, in the [embodied-ai-schemas](https://github.com/branes-ai/embodied-ai-schemas) `BenchmarkResult` format. `scripts/results_page.py` writes this page from them, and CI fails if the page and the files disagree.

- **Latency:** wall time per update after warm-up, in milliseconds, including any copies the memory space needs.
- **Energy:** joules per update, from the average power over the timed window with the idle power subtracted, in millijoules. Its source and scope follow it: a Jetson's INA3221 monitors measure the module's input, the Ventuno's INA232 the whole board's input, RAPL and powermetrics only the processor package. A dash means no power monitor was read.
- **Error:** the largest error against a reference computed in a wider format, as each workload defines it.

How to run and publish a session: [Running the workloads](../getting-started/running.md).
"""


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


def _num(x, digits=3):
    if x is None:
        return "–"
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return "%.*e" % (digits - 1, x)
    return "%.*g" % (digits, x)


def _energy(r):
    p = r.get("power")
    if not p or p.get("energy_per_inference_mj") is None:
        return "–"
    label = ", ".join(x for x in (p.get("source"), p.get("scope")) if x)
    return "%s (%s)" % (_num(p["energy_per_inference_mj"]), label) if label else _num(
        p["energy_per_inference_mj"])


def _param_key(params):
    """Sort parameter sets by their values, numbers as numbers (n = 64 before n = 256)."""
    return [(k, (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v)))
            for k, v in sorted(params.items())]


def _params(c):
    params = c.get("parameters") or {}
    return ", ".join("%s = %s" % (k, params[k]) for k in sorted(params)) or "no parameters"


def render(results):
    lines = [HEADER.format(repo=REPO)]
    if not results:
        lines.append("No sessions have been published yet.\n")
        return "\n".join(lines)

    by_workload = defaultdict(lambda: defaultdict(list))
    for rel, r in results:
        by_workload[r["model_id"]][_params(r["conditions"])].append((rel, r))

    for workload in sorted(by_workload):
        lines.append("## %s\n" % workload)
        groups = by_workload[workload]
        for params in sorted(groups, key=lambda p: _param_key(
                groups[p][0][1]["conditions"].get("parameters") or {})):
            lines.append("**%s**\n" % params)
            lines.append("| machine | session | backend | space | format | p50 ms | p99 ms | max ms "
                         "| energy mJ | error | file |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            rows = sorted(by_workload[workload][params], key=lambda x: (
                x[1]["hardware_id"], x[1]["_session"], x[1]["conditions"].get("backend") or "",
                x[1]["conditions"].get("memory_space") or "", x[1]["variant"], x[0]))
            for rel, r in rows:
                c, lat, prec = r["conditions"], r.get("latency") or {}, r.get("precision") or {}
                lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | [json](%s) |" % (
                    r["hardware_id"], r["_session"], c.get("backend") or "–",
                    c.get("memory_space") or "–", r["variant"], _num(lat.get("p50_ms")),
                    _num(lat.get("p99_ms")), _num(lat.get("max_ms")), _energy(r),
                    _num(prec.get("max_rel_error"), 2),
                    "%s/blob/main/results/%s" % (REPO, rel.replace(os.sep, "/"))))
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="fail if a result is invalid or the page is not up to date")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--page", default=PAGE)
    args = ap.parse_args(argv)
    try:
        results = load(args.results)
    except ValueError as e:
        print("results_page: %s" % e, file=sys.stderr)
        return 1
    text = render(results)
    if args.check:
        try:
            with open(args.page, encoding="utf-8") as f:
                current = f.read()
        except OSError:
            current = None
        if current != text:
            print("results_page: %s is not up to date; run python3 scripts/results_page.py"
                  % os.path.relpath(args.page, ROOT), file=sys.stderr)
            return 1
        print("results_page: %d results, page up to date" % len(results))
        return 0
    if os.path.dirname(args.page):
        os.makedirs(os.path.dirname(args.page), exist_ok=True)
    with open(args.page, "w", encoding="utf-8") as f:
        f.write(text)
    print("results_page: %d results -> %s" % (len(results), os.path.relpath(args.page, ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
