# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""P0 评估：口径对齐后（日历周窗口 + 区域均值）的零样本迁移"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s4_transfer import S4, load  # noqa
from s4_zeroshift import zero_run  # noqa
from s4c_cybzero import build_acyd, subset  # noqa

GROUPS = {"full": [0, 1, 2, 3, 4, 5, 6], "ndvi_only": [0],
          "clim_only": [2, 3, 4, 5, 6], "ndvi_prec": [0, 1]}

OUT = os.path.join(S4, "p0_eval.json")


def myload(name):
    z = np.load(os.path.join(S4, f"u_{name}.npz"), allow_pickle=True)
    return dict(X=z["X_ts"].astype(np.float32), M=z["mask"].astype(np.float32),
                S=z["X_static"].astype(np.float32), y=z["y"].astype(np.float32),
                reg=z["region"].astype(str), year=z["year"].astype(np.int32), name=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, default=24)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--which", default="all")
    ap.add_argument("--proto", default="target")
    ap.add_argument("--groups", default="all")
    a = ap.parse_args()

    out = {}
    if os.path.exists(OUT):
        try:
            out = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            out = {}

    acyd = None
    pairs = [("acyd2cyb_cw", "acyd->cyb_cw", "src"),
             ("acyd2cyb_cwstate", "acyd->cyb_cwstate", "src"),
             ("cyb_cw2acyd", "cyb_cw->acyd", "tgt"),
             ("cyb_cwstate2acyd", "cyb_cwstate->acyd", "tgt")]

    for key, tag, side in pairs:
        if a.which != "all" and key != a.which:
            continue
        if acyd is None:
            acyd = build_acyd()
            print("ACYD n=%d" % len(acyd["y"]), flush=True)
        cyb = myload("cyb_cw" if "state" not in key else "cyb_cwstate")
        src, tgt = (acyd, cyb) if side == "src" else (cyb, acyd)
        print(f"{tag}: src n={len(src['y'])} tgt n={len(tgt['y'])} "
              f"tgt_reg={len(set(tgt['reg'].tolist()))}", flush=True)
        for gname, keep in GROUPS.items():
            if a.groups != "all" and gname not in a.groups.split(","):
                continue
            k = f"{tag}|{gname}|{a.proto}"
            if k in out:
                print(f"  {k:34s} (cached) R2={out[k]['R2']:+.4f}", flush=True)
                continue
            agg = zero_run(subset(src, keep), subset(tgt, keep), a.W, a.proto, a.nfold)
            out[k] = agg
            json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"  {k:34s} R2={agg['R2']:+.4f} RMSE={agg['RMSE']:.3f} "
                  f"r={agg['r']:+.4f} MAPE={agg['MAPE_med']:.1f}%", flush=True)

    print("\n== P0 汇总 (W=%d, proto=%s) ==" % (a.W, a.proto), flush=True)
    for k in sorted(out):
        print(f"  {k:38s} R2={out[k]['R2']:+.4f} r={out[k]['r']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
