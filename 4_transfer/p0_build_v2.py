# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
P0: rebuild CY-Bench(US maize) under ACYD protocol
  (1) time axis = calendar week (no sos), window [Y-1 w40..w52] + [Y w1..w39]
  (2) space = regional weighted mean (county-level and state-level)
outputs u_cyb_cw.npz / u_cyb_cwstate.npz, same schema as u_*.npz
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

ROOT = WORK_ROOT
S0 = os.path.join(ROOT, "temp", "s0", "data", "maize", "US")
CACHE = os.path.join(S0, ".cache")
OUT = os.path.join(ROOT, "output", "s4")
TMP = os.path.join(ROOT, "temp", "s4")

N_WEEKS = 52
FILL_TH = -900.0
YEAR_MIN, YEAR_MAX = 2001, 2023
W_PRE, H_POST = 13, 39
CH = ["ndvi", "prec", "et0", "rad", "tmax", "tmin", "vpd"]
AGG_SUM = {"prec"}


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def week_agg(fname, chans, adm_set):
    p = os.path.join(CACHE, fname + ".pkl")
    log("load cache %s" % os.path.basename(p))
    df = pd.read_pickle(p)
    log("  shape=%s" % (df.shape,))
    df = df[df["adm_id"].isin(adm_set)]
    log("  rows in adm_set = %d" % len(df))
    dts = pd.to_datetime(df["date"].astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    y0 = dts.dt.year.values
    doy = dts.dt.dayofyear.values
    wk = np.clip((doy - 1) // 7, 0, 51)
    adm = df["adm_id"].values
    out = {}
    for c in chans:
        v = pd.to_numeric(df[c], errors="coerce").astype("float64").values
        v = np.where(v <= FILL_TH, np.nan, v)
        ok = np.isfinite(v) & np.isfinite(y0.astype(float))
        g = pd.DataFrame({"a": adm[ok], "y": y0[ok].astype(np.int64), "w": wk[ok], "v": v[ok]})
        gg = g.groupby(["a", "y", "w"], sort=False)["v"].agg(["sum", "count"])
        out[c] = {(k[0], int(k[1]), int(k[2])): (float(r["sum"]), int(r["count"]))
                  for k, r in gg.iterrows()}
        log("  chan %-4s -> %d cells" % (c, len(out[c])))
        del v, ok, g, gg
    del df, dts
    return out


def norm_ndvi(v):
    v = np.asarray(v, np.float64)
    v = np.where(v > 1.5, v / 10000.0, v)
    return np.where((v < 0) | (v > 1.0), np.nan, v)


def conv(c, v):
    if c == "ndvi":
        return norm_ndvi(v)
    if c == "prec":
        return v
    if c == "rad":
        return v / 1e6
    if c in ("tmax", "tmin"):
        return np.where(v > 200.0, v - 273.15, v)
    if c == "vpd":
        return v / 10.0
    return v


def main():
    ydf = pd.read_csv(os.path.join(S0, "yield_maize_US.csv"), dtype={"adm_id": str})
    ydf = ydf[(ydf["harvest_year"] >= YEAR_MIN) & (ydf["harvest_year"] <= YEAR_MAX)]
    ydf = ydf[["adm_id", "harvest_year", "yield"]].dropna()
    loc = pd.read_csv(os.path.join(S0, "location_maize_US.csv"), dtype={"adm_id": str})
    loc_map = dict(zip(loc["adm_id"], zip(loc["latitude"], loc["longitude"])))
    adm_set = set(ydf["adm_id"].unique())
    log("yield rows=%d adm=%d" % (len(ydf), len(adm_set)))

    acp = os.path.join(TMP, "p0_acc.pkl")
    if os.path.exists(acp):
        acc = pickle.load(open(acp, "rb"))
        log("hit agg cache p0_acc.pkl")
    else:
        acc = {}
        for fname, chans in (("ndvi_maize_US.csv", ["ndvi"]),
                             ("meteo_maize_US.csv", ["prec", "et0", "rad", "tmax", "tmin", "vpd"])):
            for c, bk in week_agg(fname, chans, adm_set).items():
                acc[c] = bk
        pickle.dump(acc, open(acp, "wb"))
        log("write agg cache p0_acc.pkl")

    N = len(ydf)
    adm = ydf["adm_id"].values
    yr = ydf["harvest_year"].values.astype(np.int64)
    X = np.full((N, N_WEEKS, len(CH)), np.nan, np.float64)
    for ci, c in enumerate(CH):
        bk = acc[c]
        for i in range(N):
            a, Y = adm[i], yr[i]
            for k in range(W_PRE):
                t = bk.get((a, Y - 1, 39 + k))
                if t:
                    X[i, k, ci] = t[0] if c in AGG_SUM else t[0] / max(t[1], 1)
            for k in range(H_POST):
                t = bk.get((a, Y, k))
                if t:
                    X[i, W_PRE + k, ci] = t[0] if c in AGG_SUM else t[0] / max(t[1], 1)
        log("assemble %s done" % c)

    for ci, c in enumerate(CH):
        X[:, :, ci] = conv(c, X[:, :, ci])
    X[:, :, 6] = np.where(X[:, :, 6] < 0, np.nan, X[:, :, 6])

    M = np.isfinite(X).astype(np.float32)
    core = M[:, :, :4].any(axis=2)
    cover = core.mean(axis=1)
    y = ydf["yield"].values.astype(np.float64)
    keep = (y > 0) & (cover >= 0.55)
    log("keep %d / %d (cover median %.3f)" % (keep.sum(), N, float(np.median(cover))))

    lat = np.array([loc_map.get(a, (np.nan, np.nan))[0] for a in adm], np.float64)
    lon = np.array([loc_map.get(a, (np.nan, np.nan))[1] for a in adm], np.float64)
    base = dict(X_ts=np.where(M > 0, X, 0.0).astype(np.float32), mask=M,
                X_static=np.stack([lat, lon], 1).astype(np.float32),
                y=y.astype(np.float32), year=yr.astype(np.int32),
                region=np.asarray(adm, dtype=str),
                channels=np.array(CH),
                units=np.array(["1", "mm/week", "mm/d", "MJ/m2/d", "degC", "degC", "kPa"]))
    sl = {}
    for k, v in base.items():
        if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == N:
            sl[k] = v[keep]
        else:
            sl[k] = v
    for _k, _v in sl.items():
        if hasattr(_v, "shape"):
            log("  field %-8s %s" % (_k, getattr(_v, "shape", None)))
    np.savez_compressed(os.path.join(OUT, "u_cyb_cw.npz"), **sl)
    log("write u_cyb_cw.npz X=%s n=%d" % (sl["X_ts"].shape, len(sl["y"])))

    st = np.array([str(a).rsplit("-", 1)[0] for a in sl["region"]], dtype=object)
    keys = sorted(set(zip(st.tolist(), sl["year"].tolist())))
    Xs, Ms, ys, yyr, regs, lats, lons = [], [], [], [], [], [], []
    for s, YY in keys:
        ii = np.where((st == s) & (sl["year"] == YY))[0]
        if len(ii) == 0:
            continue
        Xi, Mi = sl["X_ts"][ii], sl["mask"][ii]
        num = (Xi * Mi).sum(0)
        den = Mi.sum(0)
        Xm = np.where(den > 0, num / np.maximum(den, 1), 0.0)
        Mm = (den > 0).astype(np.float32)
        if Mm[:, :4].any(axis=1).mean() < 0.55:
            continue
        Xs.append(Xm.astype(np.float32)); Ms.append(Mm)
        ys.append(float(sl["y"][ii].mean())); yyr.append(int(YY)); regs.append(s)
        lats.append(float(np.nanmean(sl["X_static"][ii, 0])))
        lons.append(float(np.nanmean(sl["X_static"][ii, 1])))
    stt = dict(X_ts=np.stack(Xs), mask=np.stack(Ms),
               X_static=np.stack([lats, lons], 1).astype(np.float32),
               y=np.array(ys, np.float32), year=np.array(yyr, np.int32),
               region=np.array(regs, dtype=object),
               channels=np.array(CH),
               units=np.array(["1", "mm/week", "mm/d", "MJ/m2/d", "degC", "degC", "kPa"]))
    np.savez_compressed(os.path.join(OUT, "u_cyb_cwstate.npz"), **stt)
    log("write u_cyb_cwstate.npz X=%s n=%d states=%d"
        % (stt["X_ts"].shape, len(stt["y"]), len(set(regs))))

    meta = {"county": {"n": int(len(sl["y"])), "n_region": int(len(set(sl["region"].tolist()))),
                       "cover_med": round(float(np.median(cover[keep])), 4),
                       "y_med": round(float(np.median(sl["y"])), 3)},
            "state": {"n": int(len(stt["y"])), "n_region": int(len(set(regs))),
                      "y_med": round(float(np.median(ys)), 3)},
            "chan_p50": {c: round(float(np.median(sl["X_ts"][:, :, i][sl["mask"][:, :, i] > 0])), 3)
                         for i, c in enumerate(CH)},
            "missing_rate": {c: round(float(1 - sl["mask"][:, :, i].mean()), 4)
                             for i, c in enumerate(CH)}}
    json.dump(meta, open(os.path.join(OUT, "p0_build.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
