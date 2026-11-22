# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
CY-Bench maize_US -> [N,52,9] weekly tensor + [N,4] static, 与 ACYD 侧管线同构。

9 通道（与 ACYD X_ts 的 11 变量对齐，去掉 CY-Bench 无对应项的 lai_high/lai_low/snow_lwe/wind_speed）:
  0 ndvi   1 prec   2 et0   3 rad   4 tmax   5 tmin   6 vpd   7 ssm   8 rsm
  （fpar 作为 lai 替代项暂不入通道，保留在源 CSV 中）
静态 [N,4]: awc, bulk_density, drainage_class, latitude

时间轴：以 crop_calendar 的 sos(doy, 小数) 为锚点，向后切 52 个 7 天窗口（week 0 = 播种周）。
聚合：prec 取窗口内日值求和，其余取窗口内日均值。
无效值：<= -900 视为填充值，置 NaN。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

CHANNELS = ["ndvi", "prec", "et0", "rad", "tmax", "tmin", "vpd", "ssm", "rsm"]
SUM_CHANNELS = {"prec"}
VAR_SOURCE = {
    "ndvi": "ndvi_maize_US.csv",
    "prec": "meteo_maize_US.csv",
    "et0": "meteo_maize_US.csv",
    "rad": "meteo_maize_US.csv",
    "tmax": "meteo_maize_US.csv",
    "tmin": "meteo_maize_US.csv",
    "vpd": "meteo_maize_US.csv",
    "ssm": "soil_moisture_maize_US.csv",
    "rsm": "soil_moisture_maize_US.csv",
}
N_WEEKS = 52
FILL_TH = -900.0
YEAR_MIN, YEAR_MAX = 2001, 2023


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def read_csv_stream(path, usecols, adm_set, chunksize=3_000_000):
    """分块读 CSV，只保留 adm_id 在样本集合内的行。"""
    out = []
    n_total = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize,
                             dtype={"adm_id": str, "date": "int64", "crop_name": str},
                             low_memory=False):
        n_total += len(chunk)
        sub = chunk[chunk["adm_id"].isin(adm_set)]
        if len(sub):
            out.append(sub)
        log("  %s 已扫描 %d 行, 命中 %d" % (os.path.basename(path), n_total,
                                        sum(len(o) for o in out)))
    if not out:
        return pd.DataFrame(columns=usecols)
    return pd.concat(out, ignore_index=True)


def cache_path(dd, fname):
    cd = os.path.join(dd, ".cache")
    os.makedirs(cd, exist_ok=True)
    return os.path.join(cd, fname + ".pkl")


def load_source(dd, fname, need_cols, adm_set):
    """一次扫全列并缓存成 pickle，避免同一大文件被多通道重复扫描。"""
    cp = cache_path(dd, fname)
    if os.path.exists(cp):
        log("  命中缓存 %s" % os.path.basename(cp))
        df = pd.read_pickle(cp)
    else:
        t0 = time.time()
        df = read_csv_stream(os.path.join(dd, fname), need_cols, adm_set)
        df.to_pickle(cp)
        log("  写入缓存 %s (%.0fs)" % (os.path.basename(cp), time.time() - t0))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dd = args.data_dir

    # ---------- 1. 标签表 ----------
    y = pd.read_csv(os.path.join(dd, "yield_maize_US.csv"), dtype={"adm_id": str})
    y = y[(y["harvest_year"] >= YEAR_MIN) & (y["harvest_year"] <= YEAR_MAX)]
    y = y[["adm_id", "harvest_year", "yield"]].dropna()
    log("yield 过滤后 %d 条, %d 个 adm_id" % (len(y), y["adm_id"].nunique()))

    # ---------- 2. 日历 / 静态 ----------
    cal = pd.read_csv(os.path.join(dd, "crop_calendar_maize_US.csv"), dtype={"adm_id": str})
    cal = cal.dropna(subset=["sos"])[["adm_id", "sos", "eos"]]
    loc = pd.read_csv(os.path.join(dd, "location_maize_US.csv"), dtype={"adm_id": str})
    soil = pd.read_csv(os.path.join(dd, "soil_maize_US.csv"), dtype={"adm_id": str})

    df = y.merge(cal, on="adm_id", how="inner")
    adm_set = set(df["adm_id"].unique())
    log("样本 %d 条, 有日历的 adm_id %d" % (len(df), len(adm_set)))

    sos_map = dict(zip(cal["adm_id"], cal["sos"]))
    eos_map = dict(zip(cal["adm_id"], cal["eos"]))
    sos_r_map = {k: float(round(v)) for k, v in sos_map.items() if v == v}
    loc_map = dict(zip(loc["adm_id"], zip(loc["latitude"], loc["longitude"])))
    soil_map = dict(zip(soil["adm_id"], zip(soil["awc"], soil["bulk_density"],
                                            soil["drainage_class"])))

    # 先一次性缓存各源文件的全部所需列
    need = {}
    for chan in CHANNELS:
        fname = VAR_SOURCE[chan]
        need.setdefault(fname, {"adm_id", "date", "crop_name"})
        need[fname].add(chan)
    for fname, cols in need.items():
        if os.path.exists(os.path.join(dd, fname)):
            load_source(dd, fname, sorted(cols), adm_set)

    # ---------- 3. 逐变量聚合到 (adm_id, year, week) ----------
    acc = {}      # key: chan -> dict[(adm,year,week)] -> [sum, count]
    for chan in CHANNELS:
        fname = VAR_SOURCE[chan]
        path = os.path.join(dd, fname)
        if not os.path.exists(path):
            log("!! 缺失 %s, 通道 %s 置 NaN" % (fname, chan))
            acc[chan] = {}
            continue
        cols = ["adm_id", "date", chan]
        raw = load_source(dd, fname, cols, adm_set)
        if raw.empty:
            log("!! %s 无命中行" % fname)
            acc[chan] = {}
            continue
        vals = pd.to_numeric(raw[chan], errors="coerce").astype("float64")
        vals = vals.mask(vals <= FILL_TH)
        d = pd.to_datetime(raw["date"].astype("int64").astype(str), format="%Y%m%d", errors="coerce")
        ok = d.notna().values & vals.notna().values
        if not ok.any():
            acc[chan] = {}
            continue
        dts = d.values[ok].astype("datetime64[D]")
        vs = vals.values[ok]
        aa = raw["adm_id"].values[ok]
        sos_r = np.array([sos_r_map.get(a, np.nan) for a in aa], dtype="float64")
        go = ~np.isnan(sos_r)
        dts, vs, aa, sos_r = dts[go], vs[go], aa[go], sos_r[go]

        y0 = dts.astype("datetime64[Y]")
        yrow = y0.astype("int64") + 1970
        doy = (dts - y0).astype("int64") + 1
        # 播种锚定年：若日序早于 sos，则该日属于上一年的生长窗口
        anchor_year = yrow - (doy < sos_r).astype("int64")
        anchor = (anchor_year - 1970).astype("datetime64[Y]").astype("datetime64[D]")
        anchor = anchor + sos_r.astype("timedelta64[D]")
        delta = (dts - anchor).astype("int64")
        good = (delta >= 0) & (delta < N_WEEKS * 7)
        w = (delta[good] // 7).astype("int64")
        key = pd.DataFrame({"adm_id": aa[good], "year": anchor_year[good], "w": w,
                            "v": vs[good]})
        g = key.groupby(["adm_id", "year", "w"], sort=False)["v"].agg(["sum", "count"])
        buckets = {(a, int(yy), int(ww)): (float(r["sum"]), int(r["count"]))
                   for (a, yy, ww), r in g.iterrows()}
        acc[chan] = buckets
        log("  通道 %s 聚合完成, %d 个 (adm,year,week) 单元" % (chan, len(buckets)))
        del raw, vals, d

    # ---------- 4. 组装张量 ----------
    N = len(df)
    X = np.full((N, N_WEEKS, len(CHANNELS)), np.nan, dtype=np.float32)
    C = np.zeros((N, N_WEEKS), dtype=np.float32)   # 核心通道(count>0)计数
    CORE = [i for i, c in enumerate(CHANNELS) if c not in ("ssm", "rsm")]
    adm_arr = df["adm_id"].values
    yr_arr = df["harvest_year"].values.astype(int)
    for n in range(N):
        a, yy = adm_arr[n], yr_arr[n]
        for ci, chan in enumerate(CHANNELS):
            bk = acc[chan]
            for w in range(N_WEEKS):
                t = bk.get((a, yy, w))
                if t is None:
                    continue
                s_c, n_c = t
                X[n, w, ci] = (s_c if chan in SUM_CHANNELS else s_c / n_c)
        for w in range(N_WEEKS):
            C[n, w] = np.sum(~np.isnan(X[n, w, CORE]))

    cover = (C > 0).mean(axis=1)
    keep = cover >= 0.6
    log("覆盖率>=0.6 的样本 %d / %d" % (keep.sum(), N))

    # 静态
    S = np.full((N, 4), np.nan, dtype=np.float32)
    lat = np.full(N, np.nan)
    lon = np.full(N, np.nan)
    for n, a in enumerate(adm_arr):
        t = soil_map.get(a)
        if t is not None:
            S[n, 0], S[n, 1], S[n, 2] = t
        g = loc_map.get(a)
        if g is not None:
            lat[n], lon[n] = g
    S[:, 3] = lat

    sos_v = np.array([sos_map.get(a, np.nan) for a in adm_arr], dtype=np.float32)
    eos_v = np.array([eos_map.get(a, np.nan) for a in adm_arr], dtype=np.float32)

    out = {
        "X_ts": X[keep],
        "X_static": S[keep],
        "y": df["yield"].values.astype(np.float32)[keep],
        "mask": (C[keep] > 0).astype(np.float32),
        "adm_id": df["adm_id"].values[keep].astype(str),
        "year": df["harvest_year"].values.astype(np.int32)[keep],
        "lat": lat[keep].astype(np.float32),
        "lon": lon[keep].astype(np.float32),
        "sos": sos_v[keep],
        "eos": eos_v[keep],
        "channels": np.array(CHANNELS),
        "static_names": np.array(["awc", "bulk_density", "drainage_class", "latitude"]),
        "coverage": cover[keep].astype(np.float32),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **out)
    log("已写出 %s  (X_ts=%s, X_static=%s)" % (args.out, out["X_ts"].shape, out["X_static"].shape))

    meta = {
        "n_samples": int(keep.sum()),
        "n_dropped": int((~keep).sum()),
        "channels": CHANNELS,
        "years": [int(out["year"].min()), int(out["year"].max())],
        "n_adm": int(len(set(out["adm_id"]))),
        "nan_ratio_per_channel": {c: float(np.isnan(out["X_ts"][:, :, i]).mean())
                                  for i, c in enumerate(CHANNELS)},
    }
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
