# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""汇总 m4px v2 (A' 路线) 全部 lead 曲线结果 -> CSV + Markdown + 图"""
import os, json, glob, re
import numpy as np

OUT = OUT_DIR
TEMP = TEMP_DIR

files = sorted(glob.glob(os.path.join(OUT, "m4pxv2_lead_*.json")))
rows = []
for f in files:
    name = os.path.basename(f)
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    m = re.match(r"m4pxv2_lead_(.+?)_(all|first|second)_(split_[st])_H(\d+)(.*)_L(-?\d+)\.json", name)
    if not m:
        continue
    crop, grp, proto, H, tag, lfix = m.group(1), m.group(2), m.group(3), int(m.group(4)), m.group(5), int(m.group(6))
    hs = 0
    mh = re.search(r"_hs(-?\d+)", tag)
    if mh:
        hs = int(mh.group(1))
    for ld, v in j.get("lead_curve", {}).items():
        rows.append(dict(crop=crop, group=grp, protocol=proto, H=H, h_shift=hs,
                         lead=int(ld), R2=v.get("R2"), MedAPE=v.get("MedAPE"),
                         MAPE=v.get("MAPE"), wMAPE=v.get("wMAPE"), n=v.get("n"),
                         R2_std=v.get("R2_std"), seed_std=v.get("seed_std"),
                         seeds=len(v.get("R2_list", []) or []), file=name))

import csv
csv_path = os.path.join(OUT, "m4px_v2_lead_curve_summary.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("CSV ->", csv_path, len(rows), "rows")

# ---------- 主表：Split-S 基线 (h_shift=0) ----------
def pick(crop, grp, proto, hs=0):
    d = {}
    for r in rows:
        if r["crop"] == crop and r["group"] == grp and r["protocol"] == proto and r["h_shift"] == hs:
            d[r["lead"]] = r
    return d

LEADS = [16, 12, 8, 4, 2, 0]
CONFIGS = [("brazil_soybean", "all", "巴西大豆"),
           ("brazil_corn", "second", "巴西玉米-二季"),
           ("brazil_corn", "first", "巴西玉米-一季"),
           ("argentina_corn", "all", "阿根廷玉米")]

lines = []
lines.append("# A′ 路线主实验：season-complete lead 曲线（统一作物年 agri-year）\n")
lines.append("## 1. Split-S（跨区域，主结论）\n")
lines.append("| 作物/季次 | " + " | ".join(f"lead={l}w" for l in LEADS) + " |")
lines.append("|---" * (len(LEADS) + 1) + "|")
for crop, grp, label in CONFIGS:
    d = pick(crop, grp, "split_s")
    if not d:
        continue
    cells = []
    for l in LEADS:
        if l in d:
            r = d[l]
            s = r.get("seed_std")
            cells.append(f"{r['R2']:.4f}" + (f" ±{s:.4f}" if isinstance(s, (int, float)) else ""))
        else:
            cells.append("-")
    lines.append(f"| {label} | " + " | ".join(cells) + " |")

lines.append("\n## 2. Split-T（跨时间，局限分析）\n")
lines.append("| 作物/季次 | " + " | ".join(f"lead={l}w" for l in LEADS) + " |")
lines.append("|---" * (len(LEADS) + 1) + "|")
for crop, grp, label in CONFIGS:
    d = pick(crop, grp, "split_t")
    if not d:
        continue
    cells = []
    for l in LEADS:
        if l in d:
            r = d[l]
            s = r.get("seed_std")
            cells.append(f"{r['R2']:.4f}" + (f" ±{s:.4f}" if isinstance(s, (int, float)) else ""))
        else:
            cells.append("-")
    lines.append(f"| {label} | " + " | ".join(cells) + " |")

# ---------- 敏感性 ----------
lines.append("\n## 3. 官方日历 ±4 周敏感性（Split-S）\n")
lines.append("| 作物/季次 | lead | H−4 | H（基线） | H+4 | 极差 |")
lines.append("|---|---|---|---|---|---|")
SENS = [("brazil_soybean", "all", "巴西大豆"), ("brazil_corn", "second", "巴西玉米-二季"),
        ("brazil_corn", "first", "巴西玉米-一季"), ("argentina_corn", "all", "阿根廷玉米")]
for crop, grp, label in SENS:
    for l in (16, 0):
        a = pick(crop, grp, "split_s", -4).get(l)
        b = pick(crop, grp, "split_s", 0).get(l)
        c = pick(crop, grp, "split_s", 4).get(l)
        vals = [x["R2"] if x else None for x in (a, b, c)]
        rng = (max(v for v in vals if v is not None) - min(v for v in vals if v is not None)) if any(v is not None for v in vals) else None
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "-"
        lines.append(f"| {label} | {l}w | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} | {fmt(rng) if rng is not None else '-'} |")

md = "\n".join(lines) + "\n"
md_path = os.path.join(OUT, "m4px_v2_结果汇总.md")
open(md_path, "w", encoding="utf-8").write(md)
print("MD ->", md_path)
print(md)

# ---------- 图 ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, proto, title in zip(axes, ["split_s", "split_t"], ["Split-S (跨区域)", "Split-T (跨时间)"]):
        for crop, grp, label in CONFIGS:
            d = pick(crop, grp, proto)
            if not d:
                continue
            xs = sorted(d.keys(), reverse=True)
            ys = [d[x]["R2"] for x in xs]
            es = [d[x].get("seed_std") or 0 for x in xs]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=label, lw=1.8)
        ax.set_xlabel("Lead time (weeks before crop-year end)")
        ax.set_ylabel("R²")
        ax.set_title(title)
        ax.invert_xaxis()
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    png = os.path.join(OUT, "m4px_v2_lead_curves.png")
    plt.savefig(png, dpi=200)
    print("PNG ->", png)
except Exception as e:
    print("[plot fail]", e)
