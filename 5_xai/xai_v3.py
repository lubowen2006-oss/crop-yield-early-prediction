# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
W4 可解释性 v3（最终版）
================================================================
底座：A' 主实验 split_s 的 m4pxv2_* ckpt（H/L 固定、3 seed 43/44/45）
      agri-year 前缀 = [上年 w40..w52](W=13) + [本年 w1..wH]
      Split-S 目标 log(y/1000)，逆变换 *1000
已校验：argentina lead16/8/0 R2=0.8537/0.8651/0.8685；soybean 0.7367/0.7633/0.7656；
        CYB 0.6820/0.7374/0.7724（与主表一致，bias<200 kg/ha）

三个子实验（全部报跨 seed 均值 ± std，遮挡另报 bootstrap 95%CI）
  A) group_attr : |grad ⊙ x| 按语义组聚合，看组重要性随 lead 迁移        -> 主图
  B) shift_pdp  : 通道整段加性平移 (z 空间 ±0.5/±1.0σ)，保留时序形态    -> 四宫格 (a)(b)(c)
  C) occlusion  : (i) 组遮挡 (ii) 本年生育期窗口遮挡 (w1-4/5-8/9-12/13-16) -> 四宫格 (d) + 小表

输出
  output/xai_results.json
  output/fig_xai_main.png        主图：3 域 × 3 lead 组归因堆叠柱
  output/fig_xai_pdp_grid.png    四宫格：NDVI / 降水 / tmax shift-PDP + 窗口遮挡
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from m3_model import PhenoYieldNetLite
from xai_v2 import build, load_ckpt, predict, DOMAINS, LEADS, SEEDS, GROUP_ORDER, DEV

WS = os.path.dirname(HERE); OUT = os.path.join(WS, "output")
DELTAS = (-1.0, -0.5, 0.0, 0.5, 1.0)
WIN_LEN = 4


def boot_ci(v, n=2000, seed=0):
    rs = np.random.RandomState(seed)
    b = rs.choice(np.asarray(v), (n, len(v)), replace=True).mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def kg(p):
    return np.exp(np.clip(p, -4, 4)) * 1000


def main():
    rep = {"meta": {"protocol": "split_s", "scale": 1000, "seeds": SEEDS, "leads": LEADS},
           "domains": {}}
    for dom in DOMAINS:
        print(f"\n===== {dom['name']} =====", flush=True)
        d = build(dom)
        vars_, V, grp, W = d["vars"], d["V"], [__import__("xai_v2").group_of(v) for v in d["vars"]], dom["W"]
        te = np.where(d["te"])[0]
        rng = np.random.RandomState(7)
        if len(te) > 3000:
            te = rng.choice(te, 3000, replace=False)
        X = torch.as_tensor(d["A_x"][te], dtype=torch.float32, device=DEV)
        M = torch.as_tensor(d["A_m"][te], dtype=torch.float32, device=DEV)
        S = torch.as_tensor(d["X_st"][te], dtype=torch.float32, device=DEV)
        y = d["y"][te]; n_st = S.shape[1]
        col_of = {g: [i for i, v in enumerate(grp) if v == g] for g in GROUP_ORDER}
        rep["domains"][dom["name"]] = {"label": dom["label"], "vars": vars_, "groups": grp,
                                       "n_test": int(len(te)), "W": W, "H": dom["H"],
                                       "attr": {}, "pdp": {}, "occl_group": {}, "occl_window": {}}
        R = rep["domains"][dom["name"]]

        for lead in LEADS:
            Lt = d["AGRI"] - lead
            xs, ms, ss = X[:, :Lt], M[:, :Lt], S
            models = {}
            for sd in SEEDS:
                mdl = PhenoYieldNetLite(V, n_st, ch=128, dropout=0.1).to(DEV)
                mdl.load_state_dict(torch.load(load_ckpt(dom, lead, sd), map_location=DEV))
                mdl.eval(); models[sd] = mdl
            P0 = {sd: kg(predict(md, xs, ms, ss)) for sd, md in models.items()}
            ens0 = np.mean(list(P0.values()), 0)

            # ---------- A) 组梯度归因 ----------
            shares, gab = [], []
            for sd, mdl in models.items():
                acc = []
                for i in range(0, xs.shape[0], 512):
                    xb = xs[i:i + 512].clone().detach().requires_grad_(True)
                    out, _ = mdl(xb, ms[i:i + 512], ss[i:i + 512])
                    g = torch.autograd.grad(out.sum(), xb)[0]
                    acc.append((g * xb).abs().sum(1).detach().cpu().numpy())
                gx = np.concatenate(acc)
                gs = {g: float(gx[:, c].mean()) for g, c in col_of.items() if c}
                tot = sum(gs.values()) or 1.0
                shares.append({g: v / tot for g, v in gs.items()}); gab.append(gs)
            def agg(lst):
                return {k: {"mean": float(np.mean([s[k] for s in lst])),
                            "std": float(np.std([s[k] for s in lst], ddof=1))} for k in lst[0]}
            R["attr"][str(lead)] = {"Lt": int(Lt), "share": agg(shares), "abs_contrib": agg(gab)}
            print("  [A] lead=%2d " % lead +
                  " ".join(f"{k}:{R['attr'][str(lead)]['share'][k]['mean']*100:.1f}"
                           f"±{R['attr'][str(lead)]['share'][k]['std']*100:.1f}"
                           for k in GROUP_ORDER if k in shares[0]), flush=True)

            # ---------- B) shift-PDP（lead 16 / 0）----------
            if lead in (16, 0):
                sub = np.random.RandomState(0).choice(len(te), min(600, len(te)), replace=False)
                for target in ("ndvi", "prec", "tmax", "vpd"):
                    vi = None
                    for i, v in enumerate(vars_):
                        lv = v.lower()
                        if (target == "ndvi" and "ndvi" in lv) or \
                           (target == "prec" and ("prec" in lv or "reference_et" in lv)) or \
                           (target == "tmax" and ("tmax" in lv or "t2m_max" in lv)) or \
                           (target == "vpd" and ("vpd" in lv or "vapor_pressure" in lv)):
                            vi = i; break
                    if vi is None:
                        continue
                    curves = []
                    for sd, mdl in models.items():
                        cur = []
                        for dl in DELTAS:
                            xr = xs[sub].clone(); xr[:, :Lt, vi] += dl
                            cur.append(float(kg(predict(mdl, xr, ms[sub], ss[sub])).mean()))
                        curves.append(cur)
                    C = np.array(curves)
                    base = float(C.mean(1)[DELTAS.index(0.0)])
                    R["pdp"].setdefault(target, {})[str(lead)] = {
                        "var": vars_[vi], "deltas_z": list(DELTAS),
                        "pred_mean_kg": C.mean(0).tolist(), "pred_std_kg": C.std(0, ddof=1).tolist(),
                        "slope_pct_per_sigma": float((C.mean(0)[-1] - C.mean(0)[0]) / 2 / base * 100),
                        "baseline_kg": base,
                    }
                    print(f"  [B] lead={lead:>2} {target}({vars_[vi]}) "
                          f"slope={R['pdp'][target][str(lead)]['slope_pct_per_sigma']:+.1f}%/σ "
                          f"base={base:.0f} " + str(np.round(C.mean(0), 0).astype(int).tolist()), flush=True)

            # ---------- C) 遮挡：组 + 生育期窗口（lead 16 / 0）----------
            if lead in (16, 0):
                # (i) 组
                og = {}
                for g, cs in col_of.items():
                    if not cs:
                        continue
                    m2 = ms.clone()
                    for ci in cs:
                        m2[:, :Lt, ci] = 0.0
                    dv = [float(np.mean((kg(predict(md, xs, m2, ss)) - P0[sd]) / np.maximum(P0[sd], 1e-3)) * 100)
                          for sd, md in models.items()]
                    og[g] = {"mean": float(np.mean(dv)), "std": float(np.std(dv, ddof=1)), "ci95": boot_ci(dv)}
                R["occl_group"][str(lead)] = og
                print(f"  [C1] lead={lead:>2} " + " ".join(f"{k}:{v['mean']:+.1f}±{v['std']:.1f}"
                                                          for k, v in og.items()), flush=True)

                # (ii) 窗口：本年 w1..w(Lt-W)，按 4 周切；另加上年前缀整体
                n_cur = Lt - W
                wins = []
                for st in range(0, max(n_cur, 0), WIN_LEN):
                    en = min(st + WIN_LEN, n_cur)
                    if en - st >= 2:
                        wins.append((f"w{st+1}-{en}", W + st, W + en))
                wins.append(("prev-season", 0, min(W, Lt)))
                ow = {}
                for name, a, b in wins:
                    if b > Lt:
                        b = Lt
                    m2 = ms.clone(); m2[:, a:b, :] = 0.0
                    dv = [float(np.mean((kg(predict(md, xs, m2, ss)) - P0[sd]) / np.maximum(P0[sd], 1e-3)) * 100)
                          for sd, md in models.items()]
                    ow[name] = {"span": [a, b], "mean": float(np.mean(dv)),
                                "std": float(np.std(dv, ddof=1)), "ci95": boot_ci(dv)}
                R["occl_window"][str(lead)] = ow
                print(f"  [C2] lead={lead:>2} " + " ".join(f"{k}:{v['mean']:+.1f}"
                                                           for k, v in ow.items()), flush=True)

            # 记录基线 R2（与主表对齐的 sanity check）
            r2v = 1 - ((ens0 - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            R.setdefault("r2_check", {})[str(lead)] = {"r2": float(r2v), "pred_mean": float(ens0.mean()),
                                                       "y_mean": float(y.mean())}
            for md in models.values():
                del md
            torch.cuda.empty_cache()

    jp = os.path.join(OUT, "xai_results.json")
    json.dump(rep, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n[saved] {jp}")


if __name__ == "__main__":
    main()
