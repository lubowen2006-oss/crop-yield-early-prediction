# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""ACYD 预处理：features + yield -> [N,52,F] 时序张量 + 静态向量
用法: python pp_acyd.py argentina
"""
import sys, os, glob, re, json
import numpy as np
import pandas as pd

COUNTRY = sys.argv[1] if len(sys.argv) > 1 else "argentina"
ROOT = DATA_ROOT
OUT = os.path.join(ROOT, "processed")
os.makedirs(OUT, exist_ok=True)

ID = ["country", "admin_level_1", "admin_level_2", "year"]

# ---------- 1. 读入 features ----------
files = sorted(glob.glob(os.path.join(ROOT, COUNTRY, "final", "features", "*.csv")))
print(f"[{COUNTRY}] features chunks: {len(files)}")
dfs = []
for fp in files:
    d = pd.read_csv(fp, low_memory=False)
    dfs.append(d)
    print("  loaded", os.path.basename(fp), d.shape)
feat = pd.concat(dfs, ignore_index=True)
del dfs
print("features 总表:", feat.shape)

# ---------- 2. 列分组 ----------
all_cols = [c for c in feat.columns if c not in ID]
ts_map = {}   # varname -> {week: col}
static_cols = []
for c in all_cols:
    m = re.match(r"^(.+)_week_(\d{1,2})$", c)
    if m:
        ts_map.setdefault(m.group(1), {})[int(m.group(2))] = c
    else:
        static_cols.append(c)

ts_vars = sorted(ts_map.keys())
n_week = max(max(v) for v in ts_map.values())
print(f"静态列 {len(static_cols)} | 时序列 {len(ts_vars)} 变量 x {n_week} 周 = {len(ts_vars)*n_week}")

# ---------- 3. 逐作物 join + 构建张量 ----------
summary = []
crop_files = sorted(glob.glob(os.path.join(ROOT, COUNTRY, "final", "crop", "crop_*_yield.csv")))
for yf in crop_files:
    crop = os.path.basename(yf).replace("crop_", "").replace("_yield.csv", "")
    ycol = f"{crop}_yield"
    lab = pd.read_csv(yf, low_memory=False)
    if ycol not in lab.columns:
        print(f"[skip] {crop}: 无列 {ycol}")
        continue
    lab["year"] = lab["year"].astype(int)
    feat["year"] = feat["year"].astype(int)
    m = feat.merge(lab[ID + [ycol]], on=ID, how="inner")
    m = m[m[ycol].notna() & (m[ycol] > 0)]
    n = len(m)
    if n == 0:
        print(f"[skip] {crop}: join 后 0 样本")
        continue

    # 时序张量 [N, 52, F]
    ts = np.stack([m[[ts_map[v][w] for v in ts_vars]].to_numpy(dtype=np.float32) for w in range(1, n_week + 1)], axis=1)
    st = m[static_cols].to_numpy(dtype=np.float32)
    y = m[ycol].to_numpy(dtype=np.float32)
    meta = m[["country", "admin_level_1", "admin_level_2", "year", "latitude", "longitude"]].reset_index(drop=True)

    nan_ts = float(np.isnan(ts).mean())
    nan_st = float(np.isnan(st).mean())
    out = os.path.join(OUT, f"{COUNTRY}_{crop}.npz")
    np.savez_compressed(out, X_ts=ts, X_static=st, y=y,
                        years=meta["year"].to_numpy(), regions=meta["admin_level_2"].to_numpy())
    s = dict(country=COUNTRY, crop=crop, n=int(n), n_regions=int(meta["admin_level_2"].nunique()),
             year_min=int(meta["year"].min()), year_max=int(meta["year"].max()),
             nan_ts=round(nan_ts, 4), nan_static=round(nan_st, 4),
             y_p50=float(np.percentile(y, 50)), y_p01=float(np.percentile(y, 1)), y_p99=float(np.percentile(y, 99)),
             file=out)
    summary.append(s)
    print(f"  [{crop}] N={n} regions={s['n_regions']} years={s['year_min']}-{s['year_max']} "
          f"nan_ts={nan_ts:.3f} nan_st={nan_st:.3f} y_med={s['y_p50']:.1f}")

with open(os.path.join(OUT, f"summary_{COUNTRY}.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("\n完成，输出目录:", OUT)
