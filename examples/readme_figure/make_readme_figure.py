"""Figure for the README: error of beta*f vs Onsager, 2D Ising at h = 0.

cvm-bulk rectangles 2xn (Newton-Krylov; ordered branch taken below T_c where lower),
the Bethe (BP) approximation, and cluster-corrected BP from Midha and Zhang,
arXiv:2510.02290, Fig. 4c (read from the figure, about +-0.1 decade).
Data in df_all.json and mz_digitized.json; run from any directory.
df_all.json is computed from scratch by compute_data.py (several minutes with the compiled kernel).
"""
import json, math, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
D = json.load(open(os.path.join(HERE, "df_all.json")))
order = ["Bethe (BP)", "2x2", "2x3", "2x4", "2x6", "2x8"]
fig, ax = plt.subplots(figsize=(7.2, 4.8))
cols = ["#888888", "#1f4e79", "#2e75b6", "#5b9bd5", "#c55a11", "#7f3f98"]
for k, c in zip(order, cols):
    pts = [(r[0], r[1]) for r in D[k] if r[1] is not None and r[1] > 0]
    ax.semilogy([p[0] for p in pts], [p[1] for p in pts], "-o", ms=2.5, lw=1.4, color=c, label=k.replace("x", "×"))
MZ = json.load(open(os.path.join(HERE, "mz_digitized.json")))
for k, c in (("cluster w<=4", "#9fd39f"), ("cluster w<=10", "#2e8b57")):
    p = MZ[k]; ax.semilogy([a for a, b in p], [b for a, b in p], "--s", ms=4, lw=1.2, color=c, label="BP + loop clusters " + k.replace("cluster ", "").replace("<=", "≤") + " (Midha–Zhang, approx.)")
ax.axvline(0.5 * math.log(1 + math.sqrt(2)), color="k", ls="--", lw=0.8); ax.text(0.443, 3e-2, " β_c exact", fontsize=8)
ax.axvline(0.5 * math.log(2), color="#888888", ls=":", lw=0.8); ax.text(0.349, 3e-2, " β_c Bethe", fontsize=8, color="#555")
ax.set_xlabel("βJ"); ax.set_ylabel("β f − β f_exact  (per site)"); ax.set_xlim(0.2, 0.6); ax.set_ylim(1e-14, 1e-1)
ax.set_title("2D Ising, h = 0: error of the free energy per site vs Onsager", fontsize=10); ax.legend(fontsize=8, ncol=1, frameon=False, loc="lower right")
ax.grid(alpha=0.25, which="major"); fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "img", "bp_benchmark_2d_ising.png"), dpi=140)
