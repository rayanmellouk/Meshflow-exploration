"""Numbers and tables of report/report.tex, written to report/generated/ from results/raw.

    python -m analysis.report_numbers
"""
from __future__ import annotations

import math

from . import results as R

OUT = R.REPO_ROOT / "report" / "generated"


def _cross() -> tuple[dict[str, str], str]:
    L = R.l_lookup
    a, b, c, e, f = (R.load_l_onestep(), R.load_l_jacobian(), R.load_l_integration(), R.load_l_response(),
                     R.load_l_finite_difference())
    cats = R.l_categories()
    sets = [(k, m) for k in cats for m in ("test", "training")]

    def col(fn, meshes):
        return [fn(k, meshes) for k in cats]

    c95 = lambda k, m: L(a, k, m, t=0.95)["projection_coefficient_c"]
    c99 = lambda k, m: L(a, k, m, t=0.99)["projection_coefficient_c"]
    err = lambda k, m: L(a, k, m, t=0.5)["endpoint_error_median"]
    nn = lambda k, m: 100 * L(c, k, m, t0=0.5)["frac_slots_nearest_is_true_copy"]
    within = lambda k, m: 100 * L(c, k, m, t0=0.5)["frac_copy_pairs_below_threshold"]
    sel = lambda k, m: [r["selectivity_geomean"] for r in b if r["category"] == k and r["meshes"] == m]
    sel_fd = lambda k, m: [r["selectivity_geomean"] for r in f if r["category"] == k and r["meshes"] == m]
    self_s = lambda k, m: [r["endpoint_self_sensitivity"] for r in e if r["category"] == k and r["meshes"] == m
                           and r["endpoint_self_sensitivity"] is not None]
    all_sel = [s for k, m in sets for s in sel(k, m)]
    all_fd = [s for k, m in sets for s in sel_fd(k, m)]
    ratio = [err(k, "test") / err(k, "training") for k in cats]
    num = {
        "CROSSCTRAINMIN": f"{min(col(c95, 'training')):.2f}",
        "CROSSCTRAINMAX": f"{max(col(c95, 'training')):.2f}",
        "CROSSCTRAINOFF": f"{math.ceil(100 * (1 - min(L(a, k, 'training', t=t)['projection_coefficient_c'] for k in cats for t in (0.3, 0.5, 0.8, 0.9, 0.95)))):.0f}",
        "CROSSWITHINTRAINMIN": f"{min(col(within, 'training')):.0f}", "CROSSWITHINTRAINMAX": f"{max(col(within, 'training')):.0f}",
        "CROSSERRTRAINMAX": f"{max(col(err, 'training')):.4f}",
        "CROSSERRTESTMIN": f"{min(col(err, 'test')):.3f}", "CROSSERRTESTMAX": f"{max(col(err, 'test')):.3f}",
        "CROSSCTESTMIN": f"{min(col(c95, 'test')):.2f}", "CROSSCTESTMAX": f"{max(col(c95, 'test')):.2f}",
        "CROSSRATIOMIN": f"{min(ratio):.0f}", "CROSSRATIOMAX": f"{max(ratio):.0f}",
        "CROSSNNTESTMIN": f"{min(col(nn, 'test')):.0f}", "CROSSNNTESTMAX": f"{max(col(nn, 'test')):.0f}",
        "CROSSNNTRAINMIN": f"{min(col(nn, 'training')):.0f}", "CROSSNNTRAINMAX": f"{max(col(nn, 'training')):.0f}",
        "CROSSCNNTRAINMIN": f"{min(col(c99, 'training')):.2f}", "CROSSCNNTRAINMAX": f"{max(col(c99, 'training')):.2f}",
        "CROSSSMIN": f"{min(all_sel):.2f}", "CROSSSMAX": f"{max(all_sel):.2f}", "CROSSSFDMAX": f"{max(all_fd):.2f}",
        "CROSSSELFTRAINMIN": f"{min(s for k in cats for s in self_s(k, 'training')):.2f}",
        "CROSSSELFTRAINMAX": f"{max(s for k in cats for s in self_s(k, 'training')):.2f}",
        "CROSSSELFTESTMIN": f"{min(s for k in cats for s in self_s(k, 'test')):.2f}",
        "CROSSSELFTESTMAX": f"{max(s for k in cats for s in self_s(k, 'test')):.2f}",
        "CROSSNCATS": {2: "two", 3: "three", 4: "four"}[len(cats)],
    }
    rows = []
    for k in cats:
        for m in ("test", "training"):
            s = sel(k, m)
            ss = self_s(k, m)
            rows.append(
                f"{k if m == 'test' else ''} & {m} & {R.l_split_size(k, m):,} & {c95(k, m):.2f} & {c99(k, m):.2f} & "
                f"{err(k, m):.4f} & {nn(k, m):.0f} & {within(k, m):.0f} & {min(s):.2f}--{max(s):.2f} & "
                f"{min(ss):.2f}--{max(ss):.2f}\\\\"
            )
        rows.append("\\addlinespace")
    table = (
        "\\begin{table}[t]\\centering\\small\n\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{llrccccccc}\\toprule\n"
        " & & & \\multicolumn{3}{c}{One forward pass} & \\multicolumn{2}{c}{Integrated from $t_0=0.5$ (\\%)}"
        " & \\multicolumn{2}{c}{Mechanism}\\\\\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
        "Checkpoint & Meshes & Split size & $c(0.95)$ & $c(0.99)$ & Error, $t=0.5$ & Nearest is copy & "
        "Copies in radius & Selectivity $S$ & Self-sens.\\\\\\midrule\n"
        + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\caption{The same diagnostics on each released checkpoint, 56 test and 56 training meshes each. Split size: "
        "meshes of the split with 20 to 800 faces. Error: median distance of the one-step estimate to the reference, "
        "in box units. Integrated: statistics pooled over the corners and copy pairs of the 56 meshes; copies in radius: "
        "share of copy pairs closer than the merge radius. Selectivity: range over $t\\in\\{0.5,0.8,0.9,0.95,0.98\\}$ (autograd, 8 meshes; 5 for lamp training). "
        "Self-sensitivity: range over $t\\in\\{0.5,0.8,0.95\\}$.}\\label{tab:cross}\n\\end{table}\n"
    )
    return num, table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    num, table = _cross()
    (OUT / "table_cross.tex").write_text(table)
    extra = {}
    if (R.RAW_DIR / "exp9_adapter_controls.json").exists():
        from . import report_adapter
        extra, tables = report_adapter.build()
        for name, text in tables.items():
            (OUT / name).write_text(text)
    num.update(extra)
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(num.items())))
    print(f"wrote {len(num)} numbers to report/generated/")


if __name__ == "__main__":
    main()
