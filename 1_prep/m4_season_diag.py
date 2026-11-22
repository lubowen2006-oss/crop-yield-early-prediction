# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""M4-STEP5：区域主导季判定（一季 vs safrinha 二季）
限制在两段物候窗口内比较振幅，避免全周自由找峰导致的峰位漂移
"""
import json, os
import numpy as np, pandas as pd

CROPS = [("brazil_corn",     os.path.join(PROC_DIR, "m3_brazil_corn")),
         ("brazil_soybean",  os.path.join(PROC_DIR, "m3_brazil_soybean")),
         ("argentina_corn",  os.path.join(PROC_DIR, "m3_argentina_corn"))]
OUTD = os.path.join(DATA_ROOT, "processed", "m4_sos")
HERE = os.path.dirname(os.path.abspath(__file__))
W1 = (6, 18)      # 一季窗口（周，1-based 闭区间）：10-12 月播种 -> 3-4 月收获
W2 = (22, 34)     # safrinha 窗口：1-3 月播种 -> 6-8 月收获
res = {}

for crop, D in CROPS:
    meta = json.load(open(os.path.join(D, "meta.json"), encoding="utf-8"))
    i = list(meta["vars"]).index("ndvi")
    X = np.load(os.path.join(D, "X_ts.npy"), mmap_mode="r")[:, :, i]
    M = np.load(os.path.join(D, "M_ts.npy"), mmap_mode="r")[:, :, i] > 0.5
    reg = np.load(os.path.join(D, "reg_id.npy"))
    keys, inv = np.unique(reg, return_inverse=True)
    S = np.zeros((len(keys), 52)); C = np.zeros((len(keys), 52))
    np.add.at(S, inv, np.where(M, np.asarray(X, np.float32), 0)); np.add.at(C, inv, M.astype(np.float32))
    cu = np.where(C > 0, S / np.maximum(C, 1e-6), np.nan)
    cnt = np.bincount(inv)
    keep = (cnt >= 8) & (~np.isnan(cu).any(1))
    cu = cu[keep]
    a1 = cu[:, W1[0]-1:W1[1]].max(1); a2 = cu[:, W2[0]-1:W2[1]].max(1)
    base = np.nanpercentile(cu, 10, axis=1)
    amp1 = a1 - base; amp2 = a2 - base
    second = amp2 > amp1
    print(f"\n===== {crop}  usable_reg={int(keep.sum())} =====")
    print(f"窗口1(周{W1[0]}-{W1[1]})均值峰 {amp1.mean():.2f} | 窗口2(周{W2[0]}-{W2[1]})均值峰 {amp2.mean():.2f}")
    print(f"判为二季(safrinha)主导的 region 占比: {second.mean()*100:.1f}%")
    # 与州交叉
    mp_path = os.path.join(HERE, "meta", f"region_map_{crop}.csv")
    mp = pd.read_csv(mp_path) if os.path.exists(mp_path) else pd.DataFrame({"admin_level_2": [], "state": [], "lat": []})
    uniq_regions = np.load(os.path.join(DATA_ROOT, "processed", f"{crop}.npz"), allow_pickle=True)["regions"]
    # 区域名：keys 是 reg_id 索引，需按 m3 的 reg_id 顺序取；keys 来自 np.unique(reg)，与 npz regions 的顺序一致
    name_of_key = np.unique(uniq_regions)
    df = pd.DataFrame({"admin_level_2": name_of_key[keep], "second": second, "amp1": amp1, "amp2": amp2})
    df = df.merge(mp, on="admin_level_2", how="left")
    by = df.groupby("state").agg(n=("second", "size"), pct_second=("second", "mean"),
                                 lat=("lat", "mean")).sort_values("n", ascending=False)
    print(by.round(2).head(15).to_string())
    df.to_csv(os.path.join(OUT_DIR, f"season_flag_{crop}.csv"), index=False, encoding="utf-8-sig")
    res[crop] = {"n_reg": int(keep.sum()), "pct_second_season": float(second.mean())}
    np.savez_compressed(os.path.join(OUTD, f"seasondiag_{crop}.npz"), keys=name_of_key[keep],
                        second=second, amp1=amp1.astype(np.float32), amp2=amp2.astype(np.float32))

json.dump(res, open(os.path.join(OUTD, "seasondiag_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
