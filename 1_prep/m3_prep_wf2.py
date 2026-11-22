# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""v2 锚定式 walk-forward 基准生成
  对每个目标年 t（只用 <= t-1 的观测）：
    slope(t)  = 最近 W 年 全国 log 年均值 的 OLS 斜率
    level(t)  = 最近 L 年 全国 log 年均值
    nat(t)    = level(t) + slope(t) * (t - center_L)
    reg_eff(r)= 收缩(最近 L 年区域 log 均值, k=2) - 全国同期均值
    ref(t,r)  = exp(nat(t) + reg_eff(r))
  输出 D:\\acyd\\processed\\m3wf2_<crop>\\，训练脚本可零改动复用
用法: python m3_prep_wf2.py --crop argentina_corn
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--crop", required=True)
ap.add_argument("--src", default="")
ap.add_argument("--out", default="")
ap.add_argument("--L", type=int, default=5)
ap.add_argument("--W", type=int, default=20)
ap.add_argument("--k", type=float, default=2.0)
ap.add_argument("--min_years", type=int, default=5)
A = ap.parse_args()

SRC = A.src or os.path.join(DATA_ROOT, "processed", f"m3_{A.crop}")
OUT = A.out or os.path.join(DATA_ROOT, "processed", f"m3wf2_{A.crop}")
os.makedirs(OUT, exist_ok=True)
g = lambda n: np.load(os.path.join(SRC, f"{n}.npy"))
y = g("y").astype(np.float64); years = g("years").astype(np.int64); reg_id = g("reg_id").astype(np.int64)
meta = json.load(open(os.path.join(SRC, "meta.json"), encoding="utf-8"))
logy = np.log(np.maximum(y, 1.0)); uy = np.unique(years); R = int(reg_id.max() + 1)
yi = np.searchsorted(uy, years)
cnt_yr = np.zeros((len(uy), R)); sum_yr = np.zeros((len(uy), R))
np.add.at(cnt_yr, (yi, reg_id), 1.0); np.add.at(sum_yr, (yi, reg_id), logy)
tc = cnt_yr.sum(1); ts = sum_yr.sum(1)
nat = np.where(tc > 0, ts / np.maximum(tc, 1), np.nan)
print(f"[{A.crop}] N={len(y)} years={uy.min()}-{uy.max()} regions={R} L={A.L} W={A.W}")

ref = np.zeros(len(y)); info = {}
for j, t in enumerate(uy):
    hist = [i for i in range(j) if uy[i] >= t - A.W]
    if len(hist) == 0:
        natp = float(nat[j]); rf = natp
        reg = (sum_yr[j] + A.k * rf) / (cnt_yr[j] + A.k)
        ref[yi == j] = np.exp(natp + (reg - natp)[reg_id[yi == j]])
        info[int(t)] = {"level": natp, "slope_pct": 0.0, "n_hist": 0, "center": float(t)}
        continue
    use = hist if len(hist) >= A.min_years else list(range(j))
    hy = uy[use].astype(float); hm = nat[use]
    ok = ~np.isnan(hm); hy, hm = hy[ok], hm[ok]
    slope = float(np.polyfit(hy, hm, 1)[0]) if len(hy) >= A.min_years else 0.0
    Luse = [i for i in range(j)[-A.L:] if not np.isnan(nat[i])] or list(range(j))
    level = float(np.nanmean(nat[Luse]))
    w = np.array([tc[i] for i in Luse], float)
    center = float((uy[Luse] * w).sum() / max(w.sum(), 1))
    natp = level + slope * (float(t) - center)
    c = cnt_yr[Luse].sum(0); s = sum_yr[Luse].sum(0)
    rf = float(ts[Luse].sum() / max(tc[Luse].sum(), 1))
    reg_eff = (s + A.k * rf) / (c + A.k) - rf
    ref[yi == j] = np.exp(natp + reg_eff[reg_id[yi == j]])
    info[int(t)] = {"level": level, "slope_pct": slope * 100, "n_hist": len(hy),
                    "center": center, "nat_pred": natp, "n": int((yi == j).sum())}

tgt = np.log(np.maximum(y, 1.0) / ref).astype(np.float32)
tr = years <= meta["train_end"]; te = years > meta["val_end"]; va = (~tr) & (~te)
print(f"\n{'year':>6}{'slope%/yr':>11}{'level':>8}{'nat_pred':>9}{'y_mean':>8}{'ref':>8}{'ratio':>7}{'n':>6}")
for t, v in info.items():
    m = years == t
    ym, rm = y[m].mean(), ref[m].mean()
    v["y_mean"], v["ref_mean"], v["ratio"] = float(ym), float(rm), float(ym / rm)
    tag = "  <-TEST" if t > meta["val_end"] else ("  <-VAL" if t > meta["train_end"] else "")
    print(f"{t:>6}{v['slope_pct']:>11.2f}{v['level']:>8.3f}{v.get('nat_pred', v['level']):>9.3f}"
          f"{ym:>8.0f}{rm:>8.0f}{ym/rm:>7.3f}{int(m.sum()):>6}{tag}")
for nm, m in (("TRAIN", tr), ("VAL", va), ("TEST", te)):
    if m.sum(): print(f"{nm:<6} tgt mean={tgt[m].mean():+.4f} sd={tgt[m].std():.4f}  n={int(m.sum())}")

old = np.load(os.path.join(SRC, "ref_trend.npy")).astype(np.float64)
r2f = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
print("\n基准质量对照")
for nm, m in (("TRAIN", tr), ("VAL", va), ("TEST", te)):
    if not m.sum(): continue
    print(f"  {nm:<6} 新 R2={r2f(y[m], ref[m]):>7.4f} MedAPE={np.median(np.abs(ref[m]-y[m])/y[m])*100:>5.1f}% | "
          f"旧 R2={r2f(y[m], old[m]):>7.4f} MedAPE={np.median(np.abs(old[m]-y[m])/y[m])*100:>5.1f}%")

for n in ("X_ts", "M_ts", "X_st", "y", "years", "reg_id", "tgt_s"):
    np.save(os.path.join(OUT, f"{n}.npy"), g(n))
np.save(os.path.join(OUT, "ref_trend.npy"), ref.astype(np.float32))
np.save(os.path.join(OUT, "tgt_trend.npy"), tgt)
np.save(os.path.join(OUT, "ref.npy"), g("ref"))
os.makedirs(os.path.join(OUT, "ckpt"), exist_ok=True)
m2 = dict(meta); m2["ref_type"] = f"anchored_wf_L{A.L}W{A.W}"; m2["wf_L"] = A.L; m2["wf_W"] = A.W
m2["wf_info"] = info
json.dump(m2, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\n[saved] {OUT}")
