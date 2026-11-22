# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
S4 统一标准化 v2：ACYD（南美）与 CY-Bench（US）对齐到统一 7 通道 / 52 周网格

统一协议
  通道 (7): ndvi, prec, et0, rad, tmax, tmin, vpd
  量纲: ndvi 0-1 | prec 周累计 mm | et0 mm/d | rad MJ/m2/d | tmax/tmin degC | vpd kPa
  时间轴: 峰值锚定 —— NDVI 峰值固定落在 week13（生殖期对齐）
      ACYD: 双年 ext=[Y-1,Y]，在 Y 年内定位峰值 p，窗口 ext[p-13 : p-13+52]
      CYB : sos 锚定序列上循环平移，峰对齐 week13
  静态  : [latitude, longitude]
  目标  : y -> t/ha
"""
import json
import os
import numpy as np

ROOT = WORK_ROOT
OUT = os.path.join(ROOT, "output", "s4")
os.makedirs(OUT, exist_ok=True)
CYB_NPZ = os.path.join(ROOT, "output", "cyb_maize_us.npz")

TARGET = ["ndvi", "prec", "et0", "rad", "tmax", "tmin", "vpd"]
UNITS = {"ndvi": "1", "prec": "mm/week", "et0": "mm/d", "rad": "MJ/m2/d",
         "tmax": "degC", "tmin": "degC", "vpd": "kPa"}
PEAK = 13          # 峰值固定位置
NW = 52

ACYD_CH = {
    "argentina": ["lai_high", "lai_low", "ndvi", "precipitation", "reference_et", "snow_lwe",
                  "solar_radiation", "t2m_max", "t2m_min", "vapor_pressure", "wind_speed"],
    "brazil": ["cloud_cover", "lai_high", "lai_low", "ndvi", "precipitation", "reference_et",
               "snow_lwe", "solar_radiation", "t2m_max", "t2m_min", "vapor_pressure",
               "vapor_pressure_deficit", "wind_speed"],
}
SRC = {"ndvi": "ndvi", "prec": "precipitation", "et0": "reference_et", "rad": "solar_radiation",
       "tmax": "t2m_max", "tmin": "t2m_min", "ea": "vapor_pressure"}


def es_hpa(tc):
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def to_celsius(v):
    v = v.astype(np.float64)
    return np.where(v > 200.0, v - 273.15, v)


def norm_ndvi(v):
    v = np.where(v > 1.5, v / 10000.0, v.astype(np.float64))
    return np.where((v < 0) | (v > 1.0), np.nan, v)


def fill_and_smooth(a, k=3):
    """线性插值 + 滑动平均，NaN 安全；全 NaN 返回 None"""
    a = a.astype(np.float64)
    fin = np.isfinite(a)
    if fin.sum() < 8:
        return None
    idx = np.arange(len(a))
    a = np.interp(idx, idx[fin], a[fin])
    ker = np.ones(k) / k
    return np.convolve(a, ker, mode="same")


def peak_index(nd, lo, hi):
    """在 [lo,hi) 内找平滑 NDVI 峰，返回绝对索引；失败返回 -1"""
    s = fill_and_smooth(nd)
    if s is None:
        return -1
    seg = s[lo:hi]
    if not np.isfinite(seg).any():
        return -1
    return lo + int(np.argmax(seg))


def build_acyd(crop, country):
    z = np.load(os.path.join(DATA_ROOT, "processed", f"{crop}.npz"), allow_pickle=True)
    chs = ACYD_CH[country]
    ix = {c: i for i, c in enumerate(chs)}
    X = z["X_ts"]
    N = X.shape[0]
    y = z["y"].astype(np.float64)
    yr = z["years"].astype(np.int64)
    reg = z["regions"]
    lat = z["X_static"][:, 0].astype(np.float64)
    lon = z["X_static"][:, 1].astype(np.float64)

    V = np.full((N, NW, 7), np.nan, dtype=np.float64)
    V[:, :, 0] = norm_ndvi(X[:, :, ix[SRC["ndvi"]]])
    V[:, :, 1] = X[:, :, ix[SRC["prec"]]].astype(np.float64) * 7.0
    V[:, :, 2] = X[:, :, ix[SRC["et0"]]].astype(np.float64)
    V[:, :, 3] = X[:, :, ix[SRC["rad"]]].astype(np.float64) / 1e6
    tmax = to_celsius(X[:, :, ix[SRC["tmax"]]])
    tmin = to_celsius(X[:, :, ix[SRC["tmin"]]])
    ea = X[:, :, ix[SRC["ea"]]].astype(np.float64)
    V[:, :, 4] = tmax
    V[:, :, 5] = tmin
    v6 = (es_hpa(tmax) - ea) / 10.0
    V[:, :, 6] = np.where(v6 < 0, np.nan, v6)

    vpd_check = None
    if "vapor_pressure_deficit" in ix:
        nat = X[:, :, ix["vapor_pressure_deficit"]].astype(np.float64) / 10.0
        m = np.isfinite(nat) & np.isfinite(V[:, :, 6])
        if m.sum() > 1000:
            vpd_check = dict(corr=round(float(np.corrcoef(V[:, :, 6][m], nat[m])[0, 1]), 4),
                             derived_p50=round(float(np.median(V[:, :, 6][m])), 3),
                             native_p50=round(float(np.median(nat[m])), 3))
    del X

    # ---- 峰值锚定：双年拼接 ----
    row_of = {}
    for i in range(N):
        row_of[(reg[i], int(yr[i]))] = i
    A = np.full((N, NW, 7), np.nan, dtype=np.float64)
    peak_pos = np.full(N, -1, dtype=np.int32)
    prev_ok = np.zeros(N, dtype=bool)
    for i in range(N):
        j = row_of.get((reg[i], int(yr[i]) - 1))
        if j is None:
            ext = np.concatenate([np.full((NW, 7), np.nan), V[i]], 0)
        else:
            ext = np.concatenate([V[j], V[i]], 0)
            prev_ok[i] = True
        p = peak_index(ext[:, 0], NW, 2 * NW)          # 限定 Y 年内
        if p < 0:
            p = peak_index(ext[:, 0], 0, 2 * NW)
        if p < 0:
            continue
        peak_pos[i] = p % NW
        st = p - PEAK
        en = st + NW
        a = max(st, 0)
        b = min(en, 2 * NW)
        if b > a:
            A[i, a - st:b - st, :] = ext[a:b, :]

    core = np.isfinite(A[:, :, 0])
    cover = core.sum(axis=1)
    keep = (peak_pos >= 0) & (cover >= 25)
    y_med = float(np.nanmedian(y))
    conv = 0.001 if y_med > 100.0 else 1.0

    print(f"[{crop}] N={N} y_med={y_med:.1f}->{y_med*conv:.2f}t/ha prev_year={prev_ok.mean():.3f} "
          f"peak_w_med={np.median(peak_pos[peak_pos >= 0]):.0f} ndvi_valid={np.median(cover):.0f}/52 "
          f"keep={keep.sum()}", flush=True)

    M = np.isfinite(A).astype(np.float32)
    return dict(X_ts=np.where(M > 0, A, 0.0).astype(np.float32)[keep], mask=M[keep],
                X_static=np.stack([lat, lon], 1)[keep].astype(np.float32),
                y=(y * conv)[keep].astype(np.float32), year=yr[keep].astype(np.int32),
                region=np.array(reg, dtype=object)[keep],
                peak_week=peak_pos[keep].astype(np.int16),
                domain=np.array(crop), channels=np.array(TARGET),
                units=np.array([UNITS[c] for c in TARGET])), vpd_check, float(prev_ok.mean())


def build_cyb():
    z = np.load(CYB_NPZ, allow_pickle=True)
    chs = [str(c) for c in z["channels"]]
    ix = {c: i for i, c in enumerate(chs)}
    X = z["X_ts"]
    N = X.shape[0]
    V = np.full((N, NW, 7), np.nan, dtype=np.float64)
    V[:, :, 0] = norm_ndvi(X[:, :, ix["ndvi"]])
    V[:, :, 1] = X[:, :, ix["prec"]].astype(np.float64)
    V[:, :, 2] = X[:, :, ix["et0"]].astype(np.float64)
    V[:, :, 3] = X[:, :, ix["rad"]].astype(np.float64) / 1e6
    V[:, :, 4] = to_celsius(X[:, :, ix["tmax"]])
    V[:, :, 5] = to_celsius(X[:, :, ix["tmin"]])
    v6 = X[:, :, ix["vpd"]].astype(np.float64) / 10.0
    V[:, :, 6] = np.where(v6 < 0, np.nan, v6)

    # 循环平移：峰对齐 w13
    A = np.full((N, NW, 7), np.nan, dtype=np.float64)
    peak_pos = np.full(N, -1, dtype=np.int32)
    shift = np.zeros(N, dtype=np.int32)
    for i in range(N):
        p = peak_index(V[i, :, 0], 0, NW)
        if p < 0:
            continue
        peak_pos[i] = p
        sh = (p - PEAK) % NW
        shift[i] = sh
        A[i] = np.roll(V[i], -sh, axis=0)

    lat = z["lat"].astype(np.float64)
    lon = z["lon"].astype(np.float64)
    y = z["y"].astype(np.float64)
    M = np.isfinite(A).astype(np.float32)
    cover = M[:, :, 0].sum(axis=1)
    keep = (peak_pos >= 0) & (cover >= 25) & (y > 0)
    print(f"[cyb] N={N} y_med={np.nanmedian(y):.2f}t/ha y<=0={int((y<=0).sum())} "
          f"peak_w_med={np.median(peak_pos[peak_pos >= 0]):.0f} "
          f"ndvi_valid={np.median(cover):.0f}/52 keep={keep.sum()}", flush=True)
    return dict(X_ts=np.where(M > 0, A, 0.0).astype(np.float32)[keep], mask=M[keep],
                X_static=np.stack([lat, lon], 1)[keep].astype(np.float32),
                y=y[keep].astype(np.float32), year=z["year"].astype(np.int32)[keep],
                region=z["adm_id"].astype(str)[keep],
                peak_week=peak_pos[keep].astype(np.int16),
                domain=np.array("cyb_maize_us"), channels=np.array(TARGET),
                units=np.array([UNITS[c] for c in TARGET]))


def channel_stats(X, M):
    st = {}
    for i, c in enumerate(TARGET):
        v = X[:, :, i][M[:, :, i] > 0].astype(np.float64)
        if v.size == 0:
            st[c] = {}
            continue
        q = np.percentile(v, [1, 50, 99])
        st[c] = dict(n=int(v.size), mean=round(float(v.mean()), 4), std=round(float(v.std()), 4),
                     p01=round(float(q[0]), 4), p50=round(float(q[1]), 4), p99=round(float(q[2]), 4),
                     missing_rate=round(float(1 - M[:, :, i].mean()), 4))
    return st


def main():
    sets, vpd_checks, prev_rate = {}, {}, {}
    for crop, country in [("argentina_corn", "argentina"), ("brazil_soybean", "brazil"),
                          ("brazil_corn", "brazil")]:
        d, chk, pr = build_acyd(crop, country)
        sets[crop], vpd_checks[crop], prev_rate[crop] = d, chk, round(pr, 4)
        np.savez_compressed(os.path.join(OUT, f"u_{crop}.npz"), **d)
        print(f"  -> u_{crop}.npz {d['X_ts'].shape}", flush=True)
    d = build_cyb()
    sets["cyb_maize_us"] = d
    np.savez_compressed(os.path.join(OUT, "u_cyb_maize_us.npz"), **d)
    print(f"  -> u_cyb_maize_us.npz {d['X_ts'].shape}", flush=True)

    stats = {"protocol": {"channels": TARGET, "units": UNITS, "n_weeks": NW,
                          "anchor": f"NDVI 峰值锚定，峰值固定落在 week{PEAK}",
                          "acyd_window": "ext=[Y-1,Y] 双年拼接，p=Y年内NDVI峰，窗口 ext[p-13:p-13+52]",
                          "cyb_window": "sos 锚定序列循环平移 (p-13)%52",
                          "static": ["latitude", "longitude"]},
             "domains": {}, "vpd_check": vpd_checks, "acyd_prev_year_avail": prev_rate}
    for k, d in sets.items():
        pw = d["peak_week"][d["peak_week"] >= 0]
        stats["domains"][k] = {
            "n": int(len(d["y"])),
            "years": [int(d["year"].min()), int(d["year"].max())],
            "n_region": int(len(set(d["region"].tolist()))),
            "peak_week_decile": [int(np.percentile(pw, p)) for p in (10, 50, 90)],
            "y": dict(mean=round(float(d["y"].mean()), 3), std=round(float(d["y"].std()), 3),
                      p01=round(float(np.percentile(d["y"], 1)), 3),
                      p50=round(float(np.percentile(d["y"], 50)), 3),
                      p99=round(float(np.percentile(d["y"], 99)), 3)),
            "channels": channel_stats(d["X_ts"], d["mask"]),
            "static": {"lat": [round(float(d["X_static"][:, 0].min()), 2),
                               round(float(d["X_static"][:, 0].max()), 2)],
                       "lon": [round(float(d["X_static"][:, 1].min()), 2),
                               round(float(d["X_static"][:, 1].max()), 2)]},
        }
    allX = np.concatenate([d["X_ts"] for d in sets.values()], 0)
    allM = np.concatenate([d["mask"] for d in sets.values()], 0)
    stats["pooled"] = channel_stats(allX, allM)
    S = np.concatenate([d["X_static"] for d in sets.values()], 0).astype(np.float64)
    stats["static_scaler"] = {"lat_mean": round(float(S[:, 0].mean()), 4),
                              "lat_std": round(float(S[:, 0].std()), 4),
                              "lon_mean": round(float(S[:, 1].mean()), 4),
                              "lon_std": round(float(S[:, 1].std()), 4)}
    json.dump(stats, open(os.path.join(OUT, "norm_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n[vpd_check]", json.dumps(vpd_checks, ensure_ascii=False))
    for k in sets:
        c = stats["domains"][k]["channels"]
        print(f"  {k:16s} " + " | ".join(f"{n}={c[n]['p50']:.2f}" for n in TARGET))


if __name__ == "__main__":
    main()
