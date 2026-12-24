"""Numbers and table of the adapter section of report/report.tex (experiment M)."""
from __future__ import annotations

from . import results as R

ROWS = (("base", "Frozen network"), ("oracle", "True copies averaged"), ("local_s0", "Local adapter"),
        ("coupled_s0", "Coupled adapter"), ("local_weld", "Local + welding term"),
        ("coupled_weld", "Coupled + welding term"))


def build() -> tuple[dict[str, str], dict[str, str]]:
    L = R.m_lookup
    one, integ, sel, pair, gen, al = (R.load_m_onestep(), R.load_m_integration(), R.load_m_selectivity(),
                                      R.load_m_paired(), R.load_m_generation(), R.load_m_alignment())
    err = lambda t, m: L(one, t=t, method=m)["endpoint_error_median"]
    mse = lambda t, m: L(one, t=t, method=m)["endpoint_error_mean_square"]
    it = lambda m, f, t0=0.5: L(integ, t0=t0, method=m)[f]
    s = lambda m, f: L(sel, method=m, delta_tokens=0.02)[f] if any(r["method"] == m for r in sel) else None
    ts = (0.5, 0.8, 0.9, 0.95, 0.98)
    share = [(mse(t, "base") - mse(t, "local_s0")) / (mse(t, "base") - mse(t, "coupled_s0")) for t in ts]
    nofeat_late = [1 - mse(t, m) / mse(t, "base") for t in ts[1:] for m in ("local_nofeat", "coupled_nofeat")]
    cut = lambda m, f: 100 * (1 - f(0.5, m) / f(0.5, "base"))
    p8 = L(pair, stage="integration", time=0.8, method="coupled_s0", against="base",
           metric="frac_copy_pairs_below_threshold")
    removed = [1 - mse(t, m) / mse(t, "base") for t in ts for m in ("local_s0", "coupled_s0")]
    nofeat5 = [1 - mse(0.5, m) / mse(0.5, "base") for m in ("local_nofeat", "coupled_nofeat")]
    p = L(pair, stage="integration", time=0.5, method="coupled_weld", against="base",
          metric="frac_copy_pairs_below_threshold")
    q = L(pair, stage="one step", time=0.5, method="coupled_s0", against="local_s0", metric="endpoint_error_median")
    nn = [it(m, "frac_slots_nearest_is_true_copy") for m, _ in ROWS if m != "oracle"]
    g = lambda m, f: L(gen, method=m)[f]
    a = {(r["meshes"], r["alignment"], r["t"]): r["err_med"] for r in al}
    num = {
        "ADNHELD": str(L(one, t=0.5, method="base")["n_meshes"]),
        "ADERRBASE": f"{err(0.5, 'base'):.4f}", "ADERRLOCAL": f"{err(0.5, 'local_s0'):.4f}",
        "ADERRCOUPLED": f"{err(0.5, 'coupled_s0'):.4f}", "ADERRORACLE": f"{err(0.5, 'oracle'):.4f}",
        "ADORACLEPCT": f"{cut('oracle', err):.0f}", "ADORACLEMSEPCT": f"{cut('oracle', mse):.0f}",
        "ADCOUPLEDPCT": f"{cut('coupled_s0', err):.0f}", "ADCOUPLEDMSEPCT": f"{cut('coupled_s0', mse):.0f}",
        "ADNOFEATLATEMIN": f"{100 * min(nofeat_late):.0f}", "ADNOFEATLATEMAX": f"{100 * max(nofeat_late):.0f}",
        "ADINTERRBASE": f"{it('base', 'endpoint_error_median'):.3f}",
        "ADINTERRCOUPLED": f"{it('coupled_s0', 'endpoint_error_median'):.3f}",
        "ADGAPBASE": f"{it('base', 'copy_gap_median'):.4f}", "ADGAPLW": f"{it('local_weld', 'copy_gap_median'):.4f}",
        "ADWITHINBASELATE": f"{100 * it('base', 'frac_copy_pairs_below_threshold', 0.8):.0f}",
        "ADWITHINCOUPLEDLATE": f"{100 * it('coupled_s0', 'frac_copy_pairs_below_threshold', 0.8):.0f}",
        "ADWITHINLATEWINS": str(p8["n_higher"]),
        "ADSELCW": f"{s('coupled_weld', 'selectivity_vs_face_mates'):.1f}",
        "ADSELCWDIST": f"{s('coupled_weld', 'selectivity_vs_distance_matched'):.1f}",
        "ADSELNCLOSE": str(s('base', 'n_targets_matched_within_10pct')),
        "ADSELNTARGETS": str(s('base', 'n_targets')),
        "ADSELNFAR": str(s('base', 'n_targets_matched_over_10pct_farther')),
        "ADSELBASECLOSE": f"{s('base', 'selectivity_vs_distance_matched_within_10pct'):.1f}",
        "ADSELCOUPLEDCLOSE": f"{s('coupled_s0', 'selectivity_vs_distance_matched_within_10pct'):.1f}",
        "ADSELCWCLOSE": f"{s('coupled_weld', 'selectivity_vs_distance_matched_within_10pct'):.1f}",
        "ADGENMANCWMERGE": f"{100 * g('coupled_weld', 'manifold_edges_r0.0079'):.0f}",
        "ADALIGNTRAINEONE": f"{a[('training', 'e1', 0.5)]:.4f}", "ADALIGNTRAINUP": f"{a[('training', 'upstream', 0.5)]:.4f}",
        "ADRESCALENINEFIVE": f"{err(0.95, 'rescale'):.4f}", "ADBASENINEFIVE": f"{err(0.95, 'base'):.4f}",
        "ADRESCALENINEEIGHT": f"{err(0.98, 'rescale'):.4f}", "ADBASENINEEIGHT": f"{err(0.98, 'base'):.4f}",
        "ADRESCALEHALF": f"{err(0.5, 'rescale'):.3f}",
        "ADSHAREMIN": f"{100 * min(share):.0f}", "ADSHAREMAX": f"{100 * max(share):.0f}",
        "ADREMOVEDMIN": f"{100 * min(removed):.0f}", "ADREMOVEDMAX": f"{100 * max(removed):.0f}",
        "ADNOFEATMIN": f"{100 * min(nofeat5):.0f}", "ADNOFEATMAX": f"{100 * max(nofeat5):.0f}",
        "ADPAIRDIFF": f"{-q['mean_difference']:.4f}", "ADPAIRSE": f"{q['standard_error']:.4f}",
        "ADPAIRWINS": str(q["n_lower"]),
        "ADWITHINBASE": f"{100 * it('base', 'frac_copy_pairs_below_threshold'):.0f}",
        "ADWITHINCW": f"{100 * it('coupled_weld', 'frac_copy_pairs_below_threshold'):.0f}",
        "ADWITHINLW": f"{100 * it('local_weld', 'frac_copy_pairs_below_threshold'):.0f}",
        "ADWITHINLOCAL": f"{100 * it('local_s0', 'frac_copy_pairs_below_threshold'):.0f}",
        "ADWITHINWINS": str(p["n_higher"]),
        "ADNNMIN": f"{100 * min(nn):.0f}", "ADNNMAX": f"{100 * max(nn):.0f}",
        "ADDEGCW": f"{100 * it('coupled_weld', 'degenerate_faces_r0.002'):.0f}",
        "ADDEGBASE": f"{100 * it('base', 'degenerate_faces_r0.002'):.0f}",
        "ADDEGREF": f"{100 * L(integ, method='reference')['degenerate_faces_r0.002']:.0f}",
        "ADCLATEBASE": f"{L(one, t=0.98, method='base')['projection_coefficient_c']:.2f}",
        "ADCLATECOUPLED": f"{L(one, t=0.98, method='coupled_s0')['projection_coefficient_c']:.2f}",
        "ADCLATECW": f"{L(one, t=0.98, method='coupled_weld')['projection_coefficient_c']:.2f}",
        "ADSELBASE": f"{s('base', 'selectivity_vs_face_mates'):.2f}",
        "ADSELCOUPLED": f"{s('coupled_s0', 'selectivity_vs_face_mates'):.1f}",
        "ADSELCOUPLEDDIST": f"{s('coupled_s0', 'selectivity_vs_distance_matched'):.1f}",
        "ADSELBASEDIST": f"{s('base', 'selectivity_vs_distance_matched'):.1f}",
        "ADGENNNBASE": f"{g('base', 'nearest_other_face_distance_median'):.4f}",
        "ADGENNNCW": f"{g('coupled_weld', 'nearest_other_face_distance_median'):.4f}",
        "ADGENMANBASE": f"{100 * g('base', 'manifold_edges_r0.002'):.0f}",
        "ADGENMANCW": f"{100 * g('coupled_weld', 'manifold_edges_r0.002'):.0f}",
        "ADGENDEGCW": f"{100 * g('coupled_weld', 'degenerate_faces_r0.002'):.0f}",
        "ADGENMANLOCAL": f"{100 * g('local_s0', 'manifold_edges_r0.0079'):.0f}",
        "ADGENMANBASEMERGE": f"{100 * g('base', 'manifold_edges_r0.0079'):.0f}",
        "ADALIGNEONE": f"{a[('unseen', 'e1', 0.5)]:.4f}", "ADALIGNUP": f"{a[('unseen', 'upstream', 0.5)]:.4f}",
    }
    rows = []
    for m, label in ROWS:
        f = lambda v, fmt: "--" if v is None else format(v, fmt)
        rows.append(
            f"{label} & {err(0.5, m):.4f} & {err(0.95, m):.4f} & "
            f"{L(one, t=0.98, method=m)['projection_coefficient_c']:.2f} & "
            f"{100 * it(m, 'frac_copy_pairs_below_threshold'):.0f} & {100 * it(m, 'frac_slots_nearest_is_true_copy'):.0f} & "
            f"{100 * it(m, 'degenerate_faces_r0.002'):.0f} & {f(s(m, 'selectivity_vs_face_mates'), '.2f')} & "
            f"{f(s(m, 'selectivity_vs_distance_matched'), '.2f')}\\\\"
        )
    table = (
        "\\begin{table}[t]\\centering\\small\n\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{lcccccccc}\\toprule\n"
        " & \\multicolumn{3}{c}{One forward pass} & \\multicolumn{3}{c}{Integrated from $t_0=0.5$ (\\%)}"
        " & \\multicolumn{2}{c}{Selectivity, $t=0.9$}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\n"
        "Method & Error, $t=0.5$ & Error, $t=0.95$ & $c(0.98)$ & Copies in radius & Nearest is copy & "
        "Collapsed & face-mates & dist.-matched\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\caption{Adapters on the frozen table checkpoint, scored on " + num["ADNHELD"] + " held-out unseen meshes "
        "(means of per-mesh values). Error: median distance of the endpoint estimate to the reference. Collapsed faces: "
        "faces with two corners merged by a $0.002$ weld (" + num["ADDEGREF"] + "\\% for the reference meshes). "
        "Selectivity by finite differences (" + num["ADSELNTARGETS"] + " targets on 8 meshes): response to the true copy "
        "relative to the copy's face-mates, and to the corner closest in distance among faces that do not contain the "
        "vertex.}\\label{tab:adapter}\n\\end{table}\n"
    )
    return num, {"table_adapter.tex": table}
