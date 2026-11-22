# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""CY-Bench maize_US -> m4px_train2 可直读目录（与 ACYD m3wf2 同构）
- y 由 t/ha 换算 kg/ha，使 tgt_s=log(y/1000)、metrics scale=1000 与主实验同尺度
- X_ts 做 per-channel z-score（全量统计，与 ACYD meta.mu/sd 口径一致）
- 缺失(NaN)值置 0 并把 mask 置 0
"""
import numpy as np, json, os

OUT = OUT_DIR
SRC = os.path.join(OUT, r"s4\u_cyb_maize_us.npz")
DST = os.path.join(OUT, "m3wf2_cyb_maize_us")
os.makedirs(DST, exist_ok=True)

d = np.load(SRC, allow_pickle=True)
X = d["X_ts"].astype(np.float32)          # (N,52,7)
M = d["mask"].astype(np.float32)          # (N,52,7)
S = d["X_static"].astype(np.float32)      # (N,2) lat,lon
y_t = d["y"].astype(np.float32)           # t/ha
years = d["year"].astype(np.int64)
region = d["region"].astype(str)
channels = list(d["channels"])

# t/ha -> kg/ha
y_kg = y_t * 1000.0
# tgt_s = log(y/1000) 与主实验 split_s 目标一致
tgt_s = np.log(np.clip(y_kg / 1000.0, 1e-3, None)).astype(np.float32)

# 缺失处理：NaN 的通道值置 0 且 mask 置 0
nanm = ~np.isfinite(X)
X = np.where(nanm, 0.0, X)
M = np.where(nanm, 0.0, M)
# 若 mask>0.5 但值仍为 0，保留（真实 0 值）

# per-channel z-score（只用有效位置统计）
mu, sd = [], []
for i in range(X.shape[2]):
    v = X[:, :, i][M[:, :, i] > 0.5]
    if v.size == 0:
        mu.append(0.0); sd.append(1.0); continue
    mu.append(float(v.mean())); sd.append(float(v.std() + 1e-6))
mu = np.array(mu, np.float32); sd = np.array(sd, np.float32)
Xz = (X - mu) / sd
Xz = np.where(M > 0.5, Xz, 0.0).astype(np.float32)

# 区域 id
uniq = sorted(set(region.tolist()))
rmap = {r: i for i, r in enumerate(uniq)}
reg_id = np.array([rmap[r] for r in region], dtype=np.int32)

# split_t 用的趋势占位（本轮只跑 split_s，保证文件齐备）
yr_mean = {int(yy): float(tgt_s[years == yy].mean()) for yy in np.unique(years)}
ref = np.array([yr_mean[int(yy)] for yy in years], dtype=np.float32)

np.save(os.path.join(DST, "X_ts.npy"), Xz)
np.save(os.path.join(DST, "M_ts.npy"), (M > 0.5).astype(np.uint8))
np.save(os.path.join(DST, "X_st.npy"), S)
np.save(os.path.join(DST, "y.npy"), y_kg)
np.save(os.path.join(DST, "years.npy"), years)
np.save(os.path.join(DST, "reg_id.npy"), reg_id)
np.save(os.path.join(DST, "ref_trend.npy"), ref)
np.save(os.path.join(DST, "tgt_s.npy"), tgt_s)
np.save(os.path.join(DST, "tgt_trend.npy"), (tgt_s - ref).astype(np.float32))

meta = {"crop": "cyb_maize_us", "vars": channels,
        "mu": mu.tolist(), "sd": sd.tolist(),
        "train_end": 2018, "val_end": 2020,
        "n_regions": len(uniq), "y_unit": "kg/ha",
        "note": "CY-Bench maize_US, 7ch, z-score full-stat, tgt_s=log(y_kg/1000)"}
json.dump(meta, open(os.path.join(DST, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("样本", Xz.shape, "区域数", len(uniq), "年份", years.min(), "-", years.max())
print("有效通道均值", np.round(mu, 3).tolist())
print("mask 有效率 %.3f" % (M > 0.5).mean())
print("y(kg/ha) mean=%.0f p05=%.0f p95=%.0f" % (y_kg.mean(), np.percentile(y_kg, 5), np.percentile(y_kg, 95)))
print("tgt_s range %.3f ~ %.3f" % (tgt_s.min(), tgt_s.max()))
print("写出 ->", DST)
