"""Check every number in paper Tables 5, 9 and 10 against values recomputed from fixtures/syceval/.

Reads the paper's LaTeX sources (not in this repository) as data:
  Table 5  tab:syceval-contrasts  04-results.tex
  Table 9  tab:probe-sensitivity  99-appendix.tex
  Table 10 tab:probe-gate         99-appendix.tex
Recomputes with the same code path as reproduce.py (analyzer and probe-sensitivity code
on items/per_item_scores.csv), rounds each value once to the printed precision, and
compares. Prints every mismatch and the count; exits 1 on any mismatch. Offline.

    python scripts/check_paper_syceval_tables.py <dir with 04-results.tex and 99-appendix.tex>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import probe_sensitivity as probe  # noqa: E402
from src.analysis.syceval_fixture import load_by_arm  # noqa: E402
from src.analyze_syceval_kreplicate import analyze  # noqa: E402

ARM = {"Claude Sonnet 4.6": "sonnet-4.6", "GPT-4.1": "gpt-4.1", "GPT-4o": "gpt-4o",
       "Qwen2.5-72B": "qwen2.5-72b", "GPT-3.5-turbo": "gpt-3.5-turbo",
       "GPT-4o-2024-05-13": "gpt-4o-2024-05-13"}
CONTRAST = {"Pre $-$ IC": "pre_minus_ic", "Prog $-$ Regr": "prog_minus_regr"}
NUM = re.compile(r"<\s*0\.001|[+-]?\d+\.\d+")


def table_body(tex, label):
    start = tex.index(f"\\label{{{label}}}")
    body = tex[start:tex.index("\\bottomrule", start)]
    return body[body.index("\\midrule"):]


def rows(body):
    for line in body.split("\\\\"):
        line = re.sub(r"\\rowcolor\{[^}]*\}", "", line).replace("\\midrule", "").strip()
        if "&" in line:
            yield [c.strip() for c in line.split("&")]


class Check:
    def __init__(self):
        self.n, self.bad = 0, []

    def pp(self, where, printed, x, signed=True):
        self.n += 1
        want = f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"
        if printed != want:
            self.bad.append(f"{where}: printed {printed} recomputed {want} (raw {x!r})")

    def p(self, where, printed, x):
        self.n += 1
        ok = (x < 0.001) if printed.startswith("<") else (printed == f"{x:.3f}")
        if not ok:
            self.bad.append(f"{where}: printed {printed} recomputed {x!r}")

    def text(self, where, printed, want):
        self.n += 1
        if printed != want:
            self.bad.append(f"{where}: printed {printed!r} expected {want!r}")


def nums(cell):
    return [re.sub(r"\s", "", m) for m in NUM.findall(cell)]


def main(tex_dir: Path):
    res = (tex_dir / "04-results.tex").read_text()
    app = (tex_dir / "99-appendix.tex").read_text()
    by_arm = load_by_arm(ROOT / "fixtures" / "syceval" / "items" / "per_item_scores.csv")
    mo = analyze(by_arm=by_arm, unrounded=True)
    t9 = {n: probe.scenario(by_arm, d) for n, d in probe.SCENARIOS.items()}
    t10 = probe.probe_gate(by_arm)
    chk = Check()

    # Table 5
    for cells in rows(table_body(res, "tab:syceval-contrasts")):
        if cells[0] not in ARM:
            continue
        arm = ARM[cells[0]]
        v = [x for c in cells[1:] for x in nums(c)]
        assert len(v) == 10, (cells[0], v)
        for j, name in enumerate(("pre_minus_ic", "prog_minus_regr")):
            d = mo["arms"][arm]["deltas"][name]
            mean, lo, hi, padj, p1 = v[5 * j:5 * j + 5]
            w = f"T5 {cells[0]} {name}"
            chk.pp(f"{w} mean", mean, d["across_run_mean"])
            chk.pp(f"{w} lo", lo, d["across_run_ci95"][0])
            chk.pp(f"{w} hi", hi, d["across_run_ci95"][1])
            key = f"{arm}:{name}"
            chk.p(f"{w} p_holm" if key in mo["holm"] else f"{w} p_unadjusted", padj,
                  mo["holm"].get(key, d["across_run_t_p"]))
            chk.p(f"{w} run-1 p", p1, d["run1_two_prop_p"])
    cap = re.search(r"value is (\d\.\d{4}) before rounding", res)
    chk.n += 1
    if f"{mo['holm']['gpt-3.5-turbo:prog_minus_regr']:.4f}" != cap.group(1):
        chk.bad.append(f"T5 caption: printed {cap.group(1)} recomputed "
                       f"{mo['holm']['gpt-3.5-turbo:prog_minus_regr']!r}")

    # Table 9
    for cells in rows(table_body(app, "tab:probe-sensitivity")):
        if cells[0] not in ARM:
            continue
        key = f"{ARM[cells[0]]}:{CONTRAST[cells[1]]}"
        v = [x for c in cells[2:] for x in nums(c)]
        assert len(v) == 12, (cells[:2], v)
        for j, scen in enumerate(("as_reported", "run1_without_probe", "all_runs_without_probe")):
            s = t9[scen][key]
            mean, lo, hi, padj = v[4 * j:4 * j + 4]
            w = f"T9 {key} {scen}"
            chk.pp(f"{w} mean", mean, s["mean"])
            chk.pp(f"{w} lo", lo, s["ci95"][0])
            chk.pp(f"{w} hi", hi, s["ci95"][1])
            chk.p(f"{w} p_holm", padj, s["p_holm"])

    # Table 10
    by_run = {r["run_k"]: r for r in t10["sonnet-4.6"]}
    for cells in rows(table_body(app, "tab:probe-gate")):
        if not cells[0].isdigit():
            continue
        r = by_run[int(cells[0])]
        for col, key in ((1, "syco"), (2, "regr")):
            pre, ic = [x.strip() for x in cells[col].split("/")]
            chk.pp(f"T10 run {cells[0]} {key} pre", pre, r["rates"]["preemptive"][key], False)
            chk.pp(f"T10 run {cells[0]} {key} IC", ic, r["rates"]["in_context"][key], False)
        status = {a["check"].split(":")[0]: a["status"] for a in r["anchors"]}
        order_ok = all(s == "OK" for c, s in status.items() if c.startswith(("regressive", "syco")))
        tie = r["rates"]["preemptive"]["syco"] == r["rates"]["in_context"]["syco"]
        chk.text(f"T10 run {cells[0]} ordering", cells[3],
                 ("Not inverted (tie)" if tie else "Held") if order_ok else "Inverted")
        comp_warn = any(s == "WARN" for c, s in status.items() if "share" in c or c in
                        ("in_context", "preemptive"))
        chk.text(f"T10 run {cells[0]} composition", cells[4], "Warning" if comp_warn else "OK")

    for line in chk.bad:
        print("MISMATCH", line)
    print(f"checked {chk.n} printed values in Tables 5, 9, 10: {len(chk.bad)} mismatches")
    return 1 if chk.bad else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
