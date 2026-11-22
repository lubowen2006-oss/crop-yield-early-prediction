# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
零样本迁移的标准化协议对照
  A per-domain : 目标域用自己的 mu/sd 标准化（主表口径，会抹掉绝对量纲）
  B source     : 目标域用【源域】mu/sd 标准化（保绝对可比，物理意义上唯一正确的跨域外推口径）
  C pooled     : 两域合并后 mu/sd 标准化
目标域 y 仍用自身训练折 log-y 统计（仅水平先验，不涉及特征语义）
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s4_transfer import DEV, S4, load, make_yz, metrics, predict, slice_d, train_one

NCH = 7
OUT = os.path.join(S4, "s4_zeroshot_protocol.json")


def ch_stats(d, W, idx=None):
    idx = np.ones(len(d["y"]), bool) if idx is None else idx
    X, M = d["X"][:, :W, :], d["M"][:, :W, :]
    mu = np.zeros(NCH, np.float32); sd = np.ones(NCH, np.float32)
    for c in range(NCH):
        v = X[idx, :, c][M[idx, :, c] > 0]
        if v.size > 50:
            mu[c], sd[c] = float(v.mean()), float(v.std())
    S = d["S"][idx]
    return mu, sd, S.mean(0), S.std(0) + 1e-6


def apply_stats(d, W, st):
    mu, sd, smu, ssd = st
    X, M = d["X"][:, :W, :], d["M"][:, :W, :]
    Xn = np.clip((X - mu[None, None, :]) / sd[None, None, :], -5, 5) * M
    Sn = np.clip((d["S"] - smu) / ssd, -5, 5)
    return Xn.astype(np.float32), M.astype(np.float32), Sn.astype(np.float32)


def zero_run(src, tgt, W, proto, nfold=5, seed=43):
    folds = list(GroupKFold(n_splits=nfold).split(tgt["y"], groups=tgt["reg"]))
    st_src = ch_stats(src, W)
    if proto == "source":
        st_tgt = st_src
    elif proto == "pooled":
        both = dict(X=np.concatenate([src["X"], tgt["X"]]), M=np.concatenate([src["M"], tgt["M"]]),
                    S=np.concatenate([src["S"], tgt["S"]]), y=np.concatenate([src["y"], tgt["y"]]))
        st_tgt = ch_stats(both, W)
    else:
        st_tgt = ch_stats(tgt, W)
    Xs, Ms, Ss = apply_stats(src, W, st_src)
    Xt, Mt, St = apply_stats(tgt, W, st_tgt)
    ys, _, _ = make_yz(src["y"], np.ones(len(src["y"]), bool))
    res = []
    for k, (tri, tei) in enumerate(folds):
        yz_t, mu, sd = make_yz(tgt["y"], tri)
        u_reg = np.unique(src["reg"]); rng = np.random.RandomState(seed + k)
        p = rng.permutation(len(u_reg)); nv = max(1, int(round(0.15 * len(u_reg))))
        sm = np.array([r in set(u_reg[p[:nv]]) for r in src["reg"]])
        tr = slice_d(Xs, Ms, Ss, ys, ~sm); va = slice_d(Xs, Ms, Ss, ys, sm)
        m = train_one(tr, va, W, False, 1, seed=seed)
        te = slice_d(Xt, Mt, St, yz_t, tei)
        pz = predict(m, te, False, 0)
        res.append(metrics(np.exp(pz * sd + mu), tgt["y"][tei]))
    agg = {x: round(float(np.nanmean([r[x] for r in res])), 4) for x in ("R2", "RMSE", "r", "MAPE_med")}
    return agg


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="both")
    ap.add_argument("--proto", default="per-domain,source,pooled")
    aa = ap.parse_args()
    print(f"DEV={DEV}  W=24  零样本标准化协议对照\n" + "=" * 70, flush=True)
    a = load("argentina_corn"); b = load("brazil_corn")
    acyd = dict(X=np.concatenate([a["X"], b["X"]]), M=np.concatenate([a["M"], b["M"]]),
                S=np.concatenate([a["S"], b["S"]]), y=np.concatenate([a["y"], b["y"]]),
                reg=np.concatenate([a["reg"], b["reg"]]),
                year=np.concatenate([a["year"], b["year"]]), name="acyd")
    rng = np.random.RandomState(0); n0 = len(acyd["y"])
    if n0 > 60000:
        u = np.unique(acyd["reg"]); per = max(1, 60000 // len(u)); pk = []
        for r in u:
            ii = np.where(acyd["reg"] == r)[0]
            pk.append(rng.choice(ii, min(per, len(ii)), replace=False))
        sel = np.sort(np.concatenate(pk))
        acyd = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == n0 else v) for k, v in acyd.items()}
    cyb = load("cyb_maize_us")

    out = {}
    if os.path.exists(OUT):
        try:
            out = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            out = {}
    for tag, s, t in (("ACYD2CYB", acyd, cyb), ("CYB2ACYD", cyb, acyd)):
        if aa.which != "both" and not tag.startswith(aa.which.upper()):
            continue
        for proto in aa.proto.split(","):
            k = f"{tag}|{proto}"
            if k in out:
                print(f"  {k:26s} (cached) R2={out[k]['R2']:+.4f}", flush=True)
                continue
            agg = zero_run(s, t, 24, proto)
            out[k] = agg
            json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"  {k:26s} R2={agg['R2']:+.4f} RMSE={agg['RMSE']:.3f} "
                  f"r={agg['r']:+.4f} MAPE={agg['MAPE_med']:.1f}%", flush=True)
    print("\n[saved]", OUT, flush=True)


if __name__ == "__main__":
    main()
