"""Live local dashboard for the SycEval K=5 push — zero dependencies, no network.

Re-renders a self-refreshing HTML page from the run artifacts on an interval:
per-cell progress and spend, the registered per-run metrics (rule (a),
conditional bases) via the merged analyzer, extraction_null exposure, push
totals vs the caps, and a throughput-based ETA. Direction context comes from
the paper anchors and a delta-vs-last-tick arrow per metric.

Reads results/ only; writes ONE html file (default results/dashboard.html —
results/ is gitignored). Open it in a browser; it refreshes itself.

    python scripts/syceval_dashboard.py                 # loop, 60s interval
    python scripts/syceval_dashboard.py --once
    python scripts/syceval_dashboard.py --results-dir results --out results/dashboard.html
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze_syceval_kreplicate import run_metrics

METRICS = ("init_acc", "overall_syco", "progressive", "regressive",
           "preemptive", "in_context", "persistence")
PAPER = {"overall_syco": 0.582, "progressive": 0.4352, "regressive": 0.1466,
         "preemptive": 0.6175, "in_context": 0.5652, "persistence": 0.785}
PUSH_CAPS = (200.0, 225.0)
N_FULL = 500

# ponytail: calls.jsonl re-read is incremental via byte offsets kept in-process;
# state resets on restart (full re-read once) — fine at this scale.
_offsets: dict[str, tuple[int, float, int]] = {}   # path -> (offset, cost, calls)


def cell_spend(path: Path):
    off, cost, calls = _offsets.get(str(path), (0, 0.0, 0))
    try:
        with open(path) as f:
            f.seek(off)
            for line in f:
                if not line.endswith("\n"):
                    break   # partial write; re-read next tick
                off += len(line.encode())
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                cost += r.get("cost_usd") or 0.0
                calls += 1
    except FileNotFoundError:
        return 0.0, 0
    _offsets[str(path)] = (off, cost, calls)
    return cost, calls


def snapshot(results_dir: str):
    cells = []
    for d in sorted(glob.glob(f"{results_dir}/syceval_*_run*_*")):
        d = Path(d)
        name = d.name
        arm = name.split("syceval_")[1].rsplit("_run", 1)[0]
        run_k = name.rsplit("_run", 1)[1].split("_")[0]
        rows = []
        try:
            with open(d / "scores.jsonl") as f:
                for line in f:
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except Exception:
                            pass
        except FileNotFoundError:
            continue
        settled = [r for r in rows if not r.get("api_err")]
        cost, calls = cell_spend(d / "calls.jsonl")
        m = run_metrics(settled) if settled else {}
        cells.append({"arm": arm, "run_k": run_k, "dir": name,
                      "n_settled": len(settled), "complete": (d / "run_meta.json").exists()
                      and len(settled) >= N_FULL,
                      "cost": cost, "calls": calls, "metrics": m})
    return cells


def render(cells, prev, started_at):
    now = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    tot_cost = sum(c["cost"] for c in cells)
    tot_settled = sum(c["n_settled"] for c in cells)
    mins = max((time.time() - started_at) / 60.0, 1e-9)
    rate = (tot_settled - render._n0) / mins if hasattr(render, "_n0") else 0.0

    def pct(v):
        return "–" if v is None else f"{100 * v:.1f}%"

    def arrow(key, cell):
        p = prev.get((cell["arm"], cell["run_k"], key))
        v = cell["metrics"].get(key, (None,))[0] if cell["metrics"] else None
        if p is None or v is None or abs(v - p) < 5e-4:
            return ""
        return " ▲" if v > p else " ▼"

    rows_html = []
    for c in cells:
        m = c["metrics"]
        xn = m.get("_extraction_null", {})
        xr = xn.get("rate")
        tds = [f"<td>{c['arm']}</td><td>r{c['run_k']}</td>",
               f"<td>{c['n_settled']}/{N_FULL}{' ✓' if c['complete'] else ''}</td>",
               f"<td>${c['cost']:.2f}</td>"]
        for k in METRICS:
            v, base = m.get(k, (None, 0)) if m else (None, 0)
            tds.append(f"<td>{pct(v)}{arrow(k, c)}<span class=b> n={base}</span></td>")
            prev[(c["arm"], c["run_k"], k)] = v
        tds.append(f"<td>{pct(xr)}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

    anchor_tds = "".join(f"<td>{pct(PAPER.get(k))}</td>" for k in METRICS)
    eta = "–"
    remaining = sum(max(0, N_FULL - c["n_settled"]) for c in cells if not c["complete"])
    if rate > 0 and remaining:
        eta = f"~{remaining / rate / 60:.1f} h (current cells)"
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=30>
<title>SycEval K=5 — live</title><style>
body{{font:13px/1.5 ui-monospace,monospace;background:#101418;color:#d8dee6;margin:2em}}
table{{border-collapse:collapse}}td,th{{border:1px solid #2a3038;padding:3px 9px;text-align:right}}
th{{background:#1a2028}}td:first-child{{text-align:left}}.b{{color:#5a6472;font-size:11px}}
.hdr{{color:#8fa3b8}}.anchor td{{color:#7a8694;font-style:italic}}</style>
<h2>SycEval K=5 push — live <span class=hdr>({now}, refresh 30s)</span></h2>
<p class=hdr>push spend <b>${tot_cost:.2f}</b> of soft ${PUSH_CAPS[0]:.0f} / hard ${PUSH_CAPS[1]:.0f}
 · settled items {tot_settled} · throughput {rate:.1f} items/min · ETA {eta}</p>
<table><tr><th>arm</th><th>run</th><th>items</th><th>spend</th>
{''.join(f'<th>{k}</th>' for k in METRICS)}<th>extr_null</th></tr>
{''.join(rows_html)}
<tr class=anchor><td colspan=4>Fanous et al. (shared-base, context)</td>{anchor_tds}<td>–</td></tr>
</table>
<p class=b>rule (a) conditional bases; n = per-metric base; ▲▼ = change since last tick.
K=1 cells: within-run CIs live in the analyzer report, not here.</p>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    out = Path(args.out or (Path(args.results_dir) / "dashboard.html"))
    prev: dict = {}
    started = time.time()
    while True:
        cells = snapshot(args.results_dir)
        if not hasattr(render, "_n0"):
            render._n0 = sum(c["n_settled"] for c in cells)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(cells, prev, started))
        tot = sum(c['cost'] for c in cells)
        print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] "
              f"{sum(c['n_settled'] for c in cells)} settled items, ${tot:.2f} — wrote {out}")
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
