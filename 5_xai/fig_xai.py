# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""出图：fig_xai_main.png（主图）+ fig_xai_pdp_grid.png（四宫格）"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE); OUT = os.path.join(WS, "output")
R = json.load(open(os.path.join(OUT, "xai_results.json"), encoding="utf-8"))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.linewidth": 0.8, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})

DOMS = ["argentina_corn", "brazil_soybean", "cyb_maize_us"]
SHORT = {"argentina_corn": "AR corn", "brazil_soybean": "BR soybean", "cyb_maize_us": "US maize (ext.)"}
GORDER = ["Vegetation", "LAI", "Water", "Vapor", "Temperature", "Radiation", "Other"]
GC = {"Vegetation": "#1b7837", "LAI": "#7fbf7b", "Water": "#2166ac", "Vapor": "#67a9cf",
      "Temperature": "#d6604d", "Radiation": "#f4a582", "Other": "#bdbdbd"}
LEADS = [16, 8, 0]

# ---------------- 主图：组归因堆叠柱 + 植被占比趋势 ----------------
fig = plt.figure(figsize=(11.2, 4.3))
gs = GridSpec(1, 2, width_ratios=[1.75, 1.0], wspace=0.28, left=0.13, right=0.985,
              top=0.88, bottom=0.14)
ax = fig.add_subplot(gs[0, 0])
labels, ypos = [], []
y = 0
for d in DOMS:
    for lead in LEADS:
        s = R["domains"][d]["attr"][str(lead)]["share"]
        left = 0.0
        for g in GORDER:
            if g not in s:
                continue
            w = s[g]["mean"] * 100
            ax.barh(y, w, left=left, height=0.72, color=GC[g],
                    edgecolor="white", linewidth=0.4,
                    label=g if (y == 0 or g not in ax.get_legend_handles_labels()[1]) else None)
            if w > 7:
                ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center",
                        fontsize=6.6, color="white" if g in ("Vegetation", "Water", "Temperature") else "black")
            left += w
        labels.append(f"{SHORT[d]}  lead {lead}")
        ypos.append(y); y += 1
    y += 0.55
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=7.6)
ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Gradient attribution share (%)")
ax.set_title("(a) Group-level gradient attribution by lead time", loc="left", fontsize=9.5, fontweight="bold")
ax.legend(ncol=7, fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False,
          handlelength=1.1, columnspacing=0.9)
ax.grid(axis="x", lw=0.4, alpha=0.35)
ax.set_axisbelow(True)

ax2 = fig.add_subplot(gs[0, 1])
mk = {"argentina_corn": "o", "brazil_soybean": "s", "cyb_maize_us": "^"}
for d in DOMS:
    v = [R["domains"][d]["attr"][str(l)]["share"]["Vegetation"]["mean"] * 100 for l in LEADS]
    e = [R["domains"][d]["attr"][str(l)]["share"]["Vegetation"]["std"] * 100 for l in LEADS]
    ax2.errorbar(LEADS, v, yerr=e, marker=mk[d], ms=4.5, lw=1.4, capsize=2.5,
                 color={"argentina_corn": "#c51b7d", "brazil_soybean": "#4d9221",
                        "cyb_maize_us": "#2166ac"}[d], label=SHORT[d])
ax2.set_xlabel("Lead time (weeks before harvest)")
ax2.set_ylabel("Vegetation share (%)")
ax2.invert_xaxis()
ax2.set_title("(b) Vegetation reliance vs. lead time", loc="left", fontsize=9.5, fontweight="bold")
ax2.legend(fontsize=6.8, frameon=False, loc="lower right")
ax2.grid(lw=0.4, alpha=0.35); ax2.set_axisbelow(True)
fig.savefig(os.path.join(OUT, "fig_xai_main.png"), bbox_inches="tight")
plt.close(fig)
print("saved fig_xai_main.png")

# ---------------- 四宫格 ----------------
fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.9))
plt.subplots_adjust(left=0.10, right=0.985, top=0.93, bottom=0.09, wspace=0.26, hspace=0.34)
panels = [("ndvi", "(a) NDVI marginal response"), ("prec", "(b) Water supply (prec / et0)"),
          ("tmax", "(c) Maximum temperature"), ("vpd", "(d) Vapour pressure / VPD")]
colr = {"argentina_corn": "#c51b7d", "brazil_soybean": "#4d9221", "cyb_maize_us": "#2166ac"}
for k, (key, ttl) in enumerate(panels):
    a = axes[k // 2, k % 2]
    for d in DOMS:
        blk = R["domains"][d]["pdp"].get(key, {})
        for lead, ls in (("0", "-"), ("16", "--")):
            if lead not in blk:
                continue
            e = blk[lead]
            base = e["baseline_kg"]
            v = np.array(e["pred_mean_kg"]) / base * 100
            a.plot(e["deltas_z"], v, ls=ls, marker="o" if lead == "0" else "o",
                   ms=3.2, lw=1.35, color=colr[d], alpha=1.0 if lead == "0" else 0.62,
                   label=f"{SHORT[d]} lead {lead}")
    a.axhline(100, color="k", lw=0.6, alpha=0.45)
    a.axvline(0, color="k", lw=0.6, alpha=0.45)
    a.set_xlabel(r"Applied shift ($\sigma$)")
    a.set_ylabel("Predicted yield (% of baseline)")
    a.set_title(ttl, loc="left", fontsize=9.2, fontweight="bold")
    a.grid(lw=0.4, alpha=0.3); a.set_axisbelow(True)
    if k == 0:
        a.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper left")
axes[0, 1].text(0.02, 0.03, "solid: lead 0    dashed: lead 16 w",
                transform=axes[0, 1].transAxes, fontsize=6.2, color="0.35")
fig.savefig(os.path.join(OUT, "fig_xai_pdp_grid.png"), bbox_inches="tight")
plt.close(fig)
print("saved fig_xai_pdp_grid.png")

# ---------------- 生育期窗口遮挡图（单独，供正文第4宫内嵌） ----------------
fig, ax = plt.subplots(figsize=(4.3, 3.0))
w = 0.26
wins = sorted({k for d in DOMS for k in R["domains"][d]["occl_window"].get("0", {})},
              key=lambda s: (s.startswith("prev"), s))
for i, d in enumerate(DOMS):
    ow = R["domains"][d]["occl_window"].get("0", {})
    vals = [ow[k]["mean"] if k in ow else 0 for k in wins]
    errs = [ow[k]["std"] if k in ow else 0 for k in wins]
    ax.bar(np.arange(len(wins)) + (i - 1) * w, vals, w, yerr=errs, capsize=1.8,
           color=colr[d], label=SHORT[d], edgecolor="white", linewidth=0.4)
ax.axhline(0, color="k", lw=0.7)
ax.set_xticks(range(len(wins)))
ax.set_xticklabels([x.replace("prev-season", "prev\nseason").replace("-", "–") for x in wins], fontsize=6.8)
ax.set_ylabel(r"$\Delta$ predicted yield (%)")
ax.set_title("Window occlusion at lead 0", loc="left", fontsize=9.0, fontweight="bold")
ax.legend(fontsize=6.3, frameon=False)
ax.grid(axis="y", lw=0.4, alpha=0.3); ax.set_axisbelow(True)
fig.savefig(os.path.join(OUT, "fig_xai_window.png"), bbox_inches="tight")
plt.close(fig)
print("saved fig_xai_window.png")
