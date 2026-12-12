"""Fig 17, best-so-far version: lowest energy found up to evaluation k, minus E_CASCI (mHa, log y),
for the (6,7) runs on CPU and GPU. The running minimum is a staircase, so only the evaluations where
it drops (and the last one) are written: the drawn curve is exact."""
import math, sys, io, contextlib
sys.path.insert(0, sys.argv[1])                 # folder of the patched latex_report.py
import latex_report as L
cpu_dir, gpu_dir, outdir = sys.argv[2], sys.argv[3], sys.argv[4]
with contextlib.redirect_stdout(io.StringIO()):
    cpu, gpu, molecules = L.load_data(cpu_dir, gpu_dir)
CHEM_ACC = 1.6                                  # mHa
NCOLS = 4
nrows = (len(molecules) + NCOLS - 1) // NCOLS


def staircase(energies, e_ref):
    """[(k, E_best(k) - e_ref in mHa)] at k = 1, every drop of the running minimum, and the last k."""
    pts, best = [], math.inf
    for k, e in enumerate(energies, start=1):
        if e < best:
            best = e
            pts.append((k, max(1e3 * (best - e_ref), 1e-6)))
    if pts[-1][0] != len(energies):
        pts.append((len(energies), pts[-1][1]))
    return pts


curves, lo, hi = {}, math.inf, 0.0
for mol in molecules:
    cr = next(r for r in cpu[mol]["runs"] if (r["ne"], r["no"]) == (6, 7))
    gr = next(r for r in gpu[mol]["runs"] if (r["ne"], r["no"]) == (6, 7))
    e_cas = cr["E_casci"]
    c, g = staircase(cr["econv_full"], e_cas), staircase(gr["econv_full"], e_cas)
    curves[mol] = (c, g, max(len(cr["econv_full"]), len(gr["econv_full"])))
    vals = [v for _, v in c + g]
    lo, hi = min(lo, min(vals)), max(hi, max(vals))
ymin, ymax = 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi))

blocks = []
for mol, (c, g, n) in curves.items():
    xmax = round(n / 1000, 3)
    col = len(blocks) % NCOLS
    ylab = r"ylabel={$E_{\mathrm{VQE}}^{\mathrm{best}}-E_{\mathrm{CASCI}}$ [mHa]}," if col == 0 else r"ylabel={},"
    cc = " ".join(f"({k/1000:.4f},{v:.6g})" for k, v in c)
    gc = " ".join(f"({k/1000:.4f},{v:.6g})" for k, v in g)
    first = not blocks                          # the legend is taken from the first panel
    blocks.append(
        f"% === {mol} ===\n\\nextgroupplot[\n"
        + ("  legend to name=convlegend, legend columns=3,\n" if first else "")
        + f"  xmin=0, xmax={xmax},\n  ymin={ymin:g}, ymax={ymax:g},\n"
        + (f"  xlabel={{Iteration ($\\times 10^{{3}}$)}}, " if len(blocks) // NCOLS == nrows - 1 else "  xlabel={}, ")
        + f"{ylab}\n]\n"
        f"\\addplot[blue, thick, const plot, mark=none] coordinates {{{cc}}};\n"
        + ("\\addlegendentry{CPU}\n" if first else "")
        + f"\\addplot[red, dashed, thick, const plot, mark=none] coordinates {{{gc}}};\n"
        + ("\\addlegendentry{GPU}\n" if first else "")
        + f"\\addplot[gray, dashed, line width=0.9pt, mark=none] coordinates {{(0,{CHEM_ACC}) ({xmax},{CHEM_ACC})}};\n"
        + ("\\addlegendentry{Chemical accuracy (1.6\\,mHa)}\n" if first else "")
        + L.mol_label_node(mol, L.display(mol), bold=True) + "\n")

body = (r"\begin{figure*}[htbp]" + "\n" + r"\centering{%   natural size = text width: fonts stay at body size (no scaling)" + "\n"
        + r"\begin{tikzpicture}" + "\n" + r"\begin{groupplot}[" + "\n"
        + f"  group style={{group size={NCOLS} by {nrows},horizontal sep=1.1cm,vertical sep=1.6cm}},\n"
        + r"  width=0.265\textwidth, height=0.30\textwidth," + "\n"
        + r"  ymode=log," + "\n"
        + r"  tick label style={font=\normalsize}," + "\n" + r"  label style={font=\normalsize}," + "\n"
        + r"  legend style={font=\normalsize}," + "\n"
        + r"  ymajorgrids=true, grid style={dotted,gray!30}," + "\n]\n\n" + "\n".join(blocks)
        + r"\end{groupplot}" + "\n" + r"\end{tikzpicture}" + "\n}\n"
        + "\n\\vspace{4pt}\n\\pgfplotslegendfromname{convlegend}\n"
        + "\\caption{\n"
        + r"Convergence of the VQE optimization on CPU (solid blue line) and GPU (dashed red line) for each "
        + r"computed molecule in the active space $(N_e^{(a)},N_o^{(a)})=(6,7)$: lowest energy found up to "
        + r"each iteration, $E_{\mathrm{VQE}}^{\mathrm{best}}$, relative to the exact active-space energy "
        + r"$E_{\mathrm{CASCI}}$ (logarithmic $y$ axis). Every energy evaluation of the runs is included. The gray "
        + r"dashed line marks chemical accuracy (1.6\,mHa); the dotted gray lines are the grid. The CPU and GPU runs can differ in length because "
        + r"each stops after its own convergence test." + "\n}\n"
        + r"\label{fig:vqe_convergence}" + "\n" + r"\end{figure*}")
L.write_both(outdir, "fig17_convergence_best", body)
print(f"y range {ymin:g} .. {ymax:g} mHa")
for mol, (c, g, n) in curves.items():
    cross = lambda pts: next((k for k, v in pts if v < CHEM_ACC), None)
    print(f"{mol:12s} start {c[0][1]:7.2f}/{g[0][1]:7.2f}  end {c[-1][1]:.4f}/{g[-1][1]:.4f} mHa  "
          f"below 1.6 mHa at k = {cross(c)}/{cross(g)}  points {len(c)}/{len(g)}")
