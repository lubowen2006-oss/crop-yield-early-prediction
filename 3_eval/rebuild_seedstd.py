# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""从已有 m4pxv2 lead/sens JSON 重新聚合，回填 seed std 列，输出论文用表。"""
import json, glob, os, csv, re, statistics as st

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

rows = []
for fp in glob.glob(os.path.join(OUT, "m4pxv2*.json")):
    name = os.path.basename(fp)
    if "abl" in name:
        continue
    try:
        j = json.load(open(fp, encoding="utf-8"))
    except Exception:
        continue
    lc = j.get("lead_curve")
    if not lc:
        continue
    for ld, v in lc.items():
        rows.append({
            "file": name,
            "crop": j.get("crop", ""),
            "group": j.get("group", ""),
            "protocol": j.get("protocol", ""),
            "H": j.get("H"),
            "H_base": j.get("H_base", j.get("H")),
            "h_shift": j.get("h_shift", 0),
            "lead": int(ld),
            "N": j.get("N"),
            "n_vars": j.get("n_vars"),
            "R2": v.get("R2"),
            "R2_seed_std": v.get("R2_seed_std"),
            "n_seeds": len(j.get("seeds", []) or []),
            "seed_R2": "|".join(f"{x:.4f}" for x in (v.get("seed_R2") or [])),
            "RMSE": v.get("RMSE"),
            "MedAPE": v.get("MedAPE"),
            "wMAPE": v.get("wMAPE"),
            "prefix_len": v.get("prefix_len"),
            "test_n": (j.get("split_sizes") or {}).get("test"),
        })

rows.sort(key=lambda r: (r["crop"], r["group"], r["protocol"], r["h_shift"], -r["lead"]))
cols = ["crop","group","protocol","H_base","h_shift","lead","R2","R2_seed_std","n_seeds",
        "seed_R2","RMSE","MedAPE","wMAPE","prefix_len","N","test_n","n_vars","file"]
csvp = os.path.join(OUT, "m4px_v3_lead_curve_seedstd.csv")
with open(csvp, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in cols})

print(f"JSON命中 {len(set(r['file'] for r in rows))} 个，展开 {len(rows)} 行 -> {csvp}")

# 一致性检查：seed_std 覆盖率
full = [r for r in rows if r["R2_seed_std"] is not None and r["n_seeds"] >= 3]
print(f"含3seed及seed_std的行: {len(full)}/{len(rows)}")
allsd = [r["R2_seed_std"] for r in full]
if allsd:
    print(f"seed_std 范围: {min(allsd):.4f} ~ {max(allsd):.4f}, 均值 {st.mean(allsd):.4f}")

# 按 crop/group/protocol 汇总可用 lead 与 hs 组合数
from collections import defaultdict
agg = defaultdict(lambda: defaultdict(set))
for r in rows:
    agg[(r["crop"], r["group"], r["protocol"])][r["h_shift"]].add(r["lead"])
for k in sorted(agg):
    print(k, {hs: sorted(v, reverse=True) for hs, v in sorted(agg[k].items())})
json.dump(rows, open(os.path.join(OUT, "m4px_v3_rows.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
