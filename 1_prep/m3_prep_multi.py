# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
M3 Step-1 数据准备（跨作物版）
  复用 m3_prep.py 全流程 + 内置 m3_ref2.py 的 ref_trend 外推
  变量表按作物自适应，snow_lwe 若训练期近全零则自动剔除
用法: python m3_prep_multi.py --crop brazil_soybean
输出: D:\\acyd\\processed\\m3_<crop>\\
"""
import argparse, json, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--crop", required=True)
ap.add_argument("--train_end", type=int, default=2014)
ap.add_argument("--val_end", type=int, default=2019)
A = ap.parse_args()

# 巴西 13 变量（brazil_corn / brazil_soybean 同序）
VARS_BRA = ["cloud_cover", "lai_high", "lai_low", "ndvi", "precipitation", "reference_et",
            "snow_lwe", "solar_radiation", "t2m_max", "t2m_min", "vapor_pressure",
            "vapor_pressure_deficit", "wind_speed"]
# 阿根廷 11 变量（= 巴西去掉 cloud_cover 与 vapor_pressure_deficit，已用列统计核验）
VARS_ARG = ["lai_high", "lai_low", "ndvi", "precipitation", "reference_et",
            "snow_lwe", "solar_radiation", "t2m_max", "t2m_min", "vapor_pressure", "wind_speed"]

SRC = os.path.join(DATA_ROOT, "processed", f"{A.crop}.npz")
OUT = os.path.join(DATA_ROOT, "processed", f"m3_{A.crop}")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "ckpt"), exist_ok=True)
TRAIN_END, VAL_END = A.train_end, A.val_end
t0 = time.time()

d = np.load(SRC, allow_pickle=True)
X_ts_raw = d["X_ts"].astype(np.float32)
X_st = d["X_static"].astype(np.float32)
y = d["y"].astype(np.float32)
years = d["years"].astype(np.int64)
regions = d["regions"]
N, T, Vraw = X_ts_raw.shape
VARS_ALL = VARS_BRA if Vraw == 13 else VARS_ARG
assert len(VARS_ALL) == Vraw, f"var table mismatch: npz V={Vraw}"
print(f"[{A.crop}] raw X_ts{X_ts_raw.shape} X_st{X_st.shape} N={N} T={T} V={Vraw}")

# ---------- 0. snow_lwe 近全零则剔除（巴西研究区恒为 0；阿根廷有少量真实信号需保留） ----------
tr0 = years <= TRAIN_END
DROP = []
for i, v in enumerate(VARS_ALL):
    if v == "snow_lwe":
        col = X_ts_raw[tr0, :, i]
        nz = float((col[~np.isnan(col)] != 0).mean())
        print(f"  snow_lwe nonzero ratio (train) = {nz*100:.3f}%")
        if nz < 0.001:
            DROP.append(i)
KEEP = [i for i in range(Vraw) if i not in DROP]
X_ts = X_ts_raw[:, :, KEEP].copy()
del X_ts_raw
VARS = [VARS_ALL[i] for i in KEEP]
IDX_NDVI = VARS.index("ndvi"); IDX_LAI_HI = VARS.index("lai_high"); IDX_LAI_LO = VARS.index("lai_low")
print(f"  dropped: {[VARS_ALL[i] for i in DROP]} -> V={len(VARS)}")

# ---------- 1. NDVI 解码 ----------
nd = X_ts[:, :, IDX_NDVI]
enc = nd > 1.5
nd2 = np.where(enc, nd / 10000.0, nd)
nd2 = np.where(nd2 < 0, np.nan, nd2)
nd2 = np.where(nd2 > 1.2, np.nan, nd2)
X_ts[:, :, IDX_NDVI] = nd2
print(f"  NDVI: encoded={int(enc.sum())} decoded, nan_after={np.isnan(nd2).mean()*100:.2f}%")

# ---------- 2. LAI 疑缺测零值 -> nan ----------
for i in (IDX_LAI_HI, IDX_LAI_LO):
    c = X_ts[:, :, i]; z = (c == 0); c[z] = np.nan; X_ts[:, :, i] = c
    print(f"  {VARS[i]}: zero->nan {int(z.sum())}")

# ---------- 3. mask ----------
M = (~np.isnan(X_ts)).astype(np.uint8)
print(f"  mask valid ratio {M.mean()*100:.2f}%")

# ---------- 4. 训练段标准化（带 sd 下限保护 + clip） ----------
tr = years <= TRAIN_END
mu = np.zeros(len(VARS), np.float32); sd = np.ones(len(VARS), np.float32)
for i in range(len(VARS)):
    col = X_ts[tr, :, i]; col = col[~np.isnan(col)]
    mu[i] = np.mean(col)
    sd[i] = max(np.std(col), 1e-3 * max(abs(mu[i]), 1e-6))
X_ts = np.nan_to_num((X_ts - mu[None, None, :]) / sd[None, None, :], nan=0.0, posinf=0.0, neginf=0.0)
X_ts = np.clip(X_ts, -8, 8).astype(np.float32)

# ---------- 5. 静态标准化 ----------
NS = X_st.shape[1]
st_mu = np.zeros(NS, np.float32); st_sd = np.ones(NS, np.float32)
for i in range(NS):
    c = X_st[tr, i]
    lo, hi = np.percentile(c, [0.1, 99.9])
    X_st[:, i] = np.clip(X_st[:, i], lo, hi)
    st_mu[i] = c.mean(); st_sd[i] = c.std() + 1e-6
X_st = ((X_st - st_mu[None, :]) / st_sd[None, :]).astype(np.float32)

# ---------- 6. 区域编码 ----------
reg_u, reg_id = np.unique(regions, return_inverse=True)
reg_id = reg_id.astype(np.int32)
print(f"  regions: {len(reg_u)}")

# ---------- 7. ref（训练期区域收缩几何均值） ----------
logy = np.log(np.maximum(y, 1.0))
nat_log = logy[tr].mean()
K = 2.0
cnt = np.zeros(len(reg_u)); s = np.zeros(len(reg_u))
np.add.at(cnt, reg_id[tr], 1.0); np.add.at(s, reg_id[tr], logy[tr])
reg_shrunk = (s + K * nat_log) / (cnt + K)
ref = np.exp(reg_shrunk[reg_id]).astype(np.float32)
print(f"  ref: geo={np.exp(nat_log):.1f} kg/ha")

# ---------- 8. ref_trend（全国线性趋势 + 区域相对水平） ----------
uy = np.unique(years)
year_mean = np.array([logy[years == t].mean() for t in uy])
tr_years = uy[uy <= TRAIN_END]
nat_slope, nat_icpt = np.polyfit(tr_years.astype(float), year_mean[uy <= TRAIN_END], 1)
print(f"  national trend: {nat_slope*100:.3f}%/yr (+{100*(np.exp(nat_slope*10)-1):.1f}%/10yr)")
year_center = (tr_years.astype(float) * np.array([(years == t).sum() for t in tr_years])).sum() / tr.sum()
reg_base = reg_shrunk
reg_effect = reg_base - (nat_icpt + nat_slope * year_center)
ref_trend = np.exp(nat_icpt + nat_slope * years.astype(float) + reg_effect[reg_id]).astype(np.float32)


def r2(a, b): return 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()


va = (years > TRAIN_END) & (years <= VAL_END); te = years > VAL_END
print("\n=== 常数基准（无模型）===")
for nm, m in [("TRAIN", tr), ("VAL", va), ("TEST", te)]:
    for lab, rf in [("ref(level)", ref), ("ref_trend", ref_trend)]:
        yp = rf[m].astype(np.float64)
        print(f"  {nm:<5} {lab:<10} R2={r2(y[m], yp):>7.4f} MedAPE={np.median(np.abs(yp-y[m])/y[m])*100:>5.1f}% "
              f"logratio={np.mean(np.log(y[m]/yp)):+.3f}")

# ---------- 9. 目标 ----------
tgt_t = np.log(np.maximum(y, 1.0) / ref).astype(np.float32)
tgt_s = np.log(np.maximum(y, 1.0) / 1000.0).astype(np.float32)
tgt_trend = np.log(np.maximum(y, 1.0) / ref_trend).astype(np.float32)
for nm, tg in [("tgt_t", tgt_t), ("tgt_s", tgt_s), ("tgt_trend", tgt_trend)]:
    print(f"  {nm}: train mean={tg[tr].mean():+.4f} std={tg[tr].std():.4f} | test mean={tg[te].mean():+.4f} std={tg[te].std():.4f}")

# ---------- 10. 落盘 ----------
for k, v in dict(X_ts=X_ts, M_ts=M, X_st=X_st, y=y, years=years, reg_id=reg_id,
                 ref=ref, ref_trend=ref_trend, tgt_t=tgt_t, tgt_s=tgt_s, tgt_trend=tgt_trend).items():
    np.save(os.path.join(OUT, f"{k}.npy"), v)
np.save(os.path.join(OUT, "split_train.npy"), tr)
np.save(os.path.join(OUT, "split_val.npy"), va)
np.save(os.path.join(OUT, "split_test.npy"), te)
meta = {"crop": A.crop, "vars": VARS, "mu": mu.tolist(), "sd": sd.tolist(),
        "st_mu": st_mu.tolist(), "st_sd": st_sd.tolist(), "nat_geo": float(np.exp(nat_log)),
        "shrink_k": K, "train_end": TRAIN_END, "val_end": VAL_END,
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "n_regions": int(len(reg_u)), "n_samples": int(N), "T": int(T),
        "dropped_vars": [VARS_ALL[i] for i in DROP]}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nsplit: train={tr.sum()} val={va.sum()} test={te.sum()}")
print(f"saved -> {OUT}  ({time.time()-t0:.1f}s)")
