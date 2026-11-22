# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
S4c 跨数据集零样本的通道子集拆解（ACYD <-> CYB）
关键问题: 气候通道在两域域内都是主导（ACYD clim_only≈full，CYB clim_only 0.74），
          而气候通道在 ACYD 内部跨子域迁移中已失效。
          若跨洲零样本在"仅 ndvi"下转正、在"仅气候"下仍深负，则崩塌主因即气候通道的负迁移。
数据口径与 S4 主实验严格一致（ACYD = AR 全量 + BR 下采样至 60k）
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s4_transfer import S4, load
from s4_zeroshift import zero_run

OUT = os.path.join(S4, "s4c_cybzero.json")
GROUPS = {"ndvi_only": [0], "clim_only": [2, 3, 4, 5, 6], "ndvi_prec": [0, 1]}


def subset(d, keep):
    d = dict(d)
    X, M = d["X"].copy(), d["M"].copy()
    drop = [c for c in range(X.shape[2]) if c not in keep]
    X[:, :, drop] = 0.0
    M[:, :, drop] = 0.0
    d["X"], d["M"] = X, M
    return d


def build_acyd():
    ac, br = load("argentina_corn"), load("brazil_corn")
    acyd = dict(X=np.concatenate([ac["X"], br["X"]]), M=np.concatenate([ac["M"], br["M"]]),
                S=np.concatenate([ac["S"], br["S"]]), y=np.concatenate([ac["y"], br["y"]]),
                reg=np.concatenate([ac["reg"], br["reg"]]))
    rng = np.random.RandomState(0)
    n0 = len(acyd["y"])
    u = np.unique(acyd["reg"])
    per = max(1, 60000 // len(u))
    pick = []
    for r in u:
        ii = np.where(acyd["reg"] == r)[0]
        pick.append(rng.choice(ii, min(per, len(ii)), replace=False))
    sel = np.sort(np.concatenate(pick))
    return {k: (v[sel] if (isinstance(v, np.ndarray) and len(v) == n0) else v) for k, v in acyd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="acyd2cyb", choices=["acyd2cyb", "cyb2acyd"])
    ap.add_argument("--group", default="all")
    ap.add_argument("--W", type=int, default=24)
    ap.add_argument("--nfold", type=int, default=5)
    a = ap.parse_args()

    acyd, cyb = build_acyd(), load("cyb_maize_us")
    if a.which == "acyd2cyb":
        src, tgt, tag = acyd, cyb, "ACYD2CYB"
    else:
        src, tgt, tag = cyb, acyd, "CYB2ACYD"
    print(f"{tag} src n={len(src['y'])} tgt n={len(tgt['y'])}", flush=True)

    out = {}
    if os.path.exists(OUT):
        try:
            out = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            out = {}

    for name, keep in GROUPS.items():
        if a.group != "all" and name != a.group:
            continue
        key = f"{tag}|{name}"
        if key in out:
            print(f"  {key:22s} (cached) R2={out[key]['R2']:+.4f}", flush=True)
            continue
        agg = zero_run(subset(src, keep), subset(tgt, keep), a.W, "target", a.nfold)
        out[key] = agg
        json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"  {key:22s} R2={agg['R2']:+.4f} RMSE={agg['RMSE']:.3f} r={agg['r']:+.4f}", flush=True)

    print(f"\n== {tag} 通道子集（零样本, W={a.W}）==", flush=True)
    for k in sorted(out):
        print(f"  {k:26s} R2={out[k]['R2']:+.4f} r={out[k]['r']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
