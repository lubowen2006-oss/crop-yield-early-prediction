# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
W4 可解释性 v2：通道×lead 梯度归因 + PDP + 通道遮挡反事实
------------------------------------------------------------------
复用 A' 主实验（m4px_train2.py）的 agri-year 组装 / split_s 划分 / 3-seed 集成口径，不重新训练。
Split-S 目标为 log(y/1000)，逆变换 scale=1000（修正 v1 误用 ref_trend）。

三个子实验，全部报跨 seed 均值 ± std：
  1) Attr : |grad ⊙ x| 按语义组聚合，看组重要性随 lead 迁移
  2) PDP  : 组代表通道分位扫描（0.1/0.3/0.5/0.7/0.9）
  3) Occ  : lead=16 逐组 mask=0 的 Δpred（全体测样本 + bootstrap 95%CI，另附高误差子集）

输出 output/xai_results.json
用法: python xai_m4px.py
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from m3_model import PhenoYieldNetLite

WS = os.path.dirname(HERE)
OUT = os.path.join(WS, "output")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DOMAINS = [
    dict(name="argentina_corn", data=os.path.join(DATA_ROOT, "processed", "m3_argentina_corn"), H=22, W=13,
         label="ACYD Argentina corn"),
    dict(name="brazil_soybean", data=os.path.join(DATA_ROOT, "processed", "m3_brazil_soybean"), H=15, W=13,
         label="ACYD Brazil soybean"),
    dict(name="cyb_maize_us", data=os.path.join(OUT, "m3wf2_cyb_maize_us"), H=22, W=13,
         label="CY-Bench maize_US (external)"),
]
LEADS = [16, 8, 0]
SEEDS = [43, 44, 45]
GROUP_ORDER = ["Vegetation", "LAI", "Water", "Vapor", "Temperature", "Radiation", "Other"]


def group_of(v):
    v = v.lower()
    if "ndvi" in v or "evi" in v:
        return "Vegetation"
    if "lai" in v:
        return "LAI"
    if "prec" in v or "reference_et" in v or v in ("et0", "et"):
        return "Water"
    if "vapor" in v or "vpd" in v or "humid" in v:
        return "Vapor"
    if "t2m" in v or "tmax" in v or "tmin" in v or "temp" in v:
        return "Temperature"
    if "rad" in v or "solar" in v:
        return "Radiation"
    return "Other"


def build(dom):
    D, Wd, Hh = dom["data"], dom["W"], dom["H"]
    X_ts = np.load(os.path.join(D, "X_ts.npy")); M_ts = np.load(os.path.join(D, "M_ts.npy"))
    X_st = np.load(os.path.join(D, "X_st.npy")); y = np.load(os.path.join(D, "y.npy"))
    years = np.load(os.path.join(D, "years.npy")); reg = np.load(os.path.join(D, "reg_id.npy"))
    meta = json.load(open(os.path.join(D, "meta.json"), encoding="utf-8"))
    N, T, V = X_ts.shape
    AGRI = Wd + Hh
    A_x = np.zeros((N, AGRI, V), np.float32); A_m = np.zeros((N, AGRI, V), np.float32)
    A_x[:, Wd:, :] = X_ts[:, :Hh, :]; A_m[:, Wd:, :] = M_ts[:, :Hh, :]
    row = {(int(reg[i]), int(years[i])): i for i in range(N)}
    pid = np.array([row.get((int(reg[i]), int(years[i]) - 1), -1) for i in range(N)])
    ok = pid >= 0
    A_x[ok, :Wd, :] = X_ts[pid[ok]][:, 52 - Wd:52, :]
    A_m[ok, :Wd, :] = M_ts[pid[ok]][:, 52 - Wd:52, :]

    rng0 = np.random.RandomState(42)
    u = np.unique(reg); perm = rng0.permutation(len(u))
    n_tr = int(round(0.7 * len(u))); n_va = int(round(0.15 * len(u)))
    te = np.isin(reg, u[perm[n_tr + n_va:]])
    return dict(A_x=np.nan_to_num(A_x), A_m=A_m, X_st=np.nan_to_num(X_st), y=y,
                vars=list(meta["vars"]), AGRI=AGRI, te=te, N=N, V=V)


def load_ckpt(dom, lead, seed):
    f = os.path.join(dom["data"], "ckpt",
                     f"m4pxv2_{dom['name']}_all_split_s_H{dom['H']}_L{lead}_L{lead}_s{seed}.pt")
    assert os.path.exists(f), f"缺 ckpt: {f}"
    m = PhenoYieldNetLite(0, 0)  # placeholder, rebuilt in caller with proper dims
    return f


def make(f, V, n_st):
    sds = torch.load(f, map_location=DEV)
    mdl = PhenoYieldNetLite(V, n_st, ch=128, dropout=0.1).to(DEV)
    mdl.load_state_dict(sds); mdl.eval()
    return mdl


def predict(mdl, x, m, s, bs=1024):
    outs = []
    for i in range(0, x.shape[0], bs):
        with torch.no_grad():
            o, _ = mdl(x[i:i + bs], m[i:i + bs], s[i:i + bs])
        outs.append(o.float().cpu().numpy())
    return np.concatenate(outs)


def grad_once(mdl, x, m, s, bs=512):
    gxs = []
    for i in range(0, x.shape[0], bs):
        xb = x[i:i + bs].clone().detach().requires_grad_(True)
        out, _ = mdl(xb, m[i:i + bs], s[i:i + bs])
        g = torch.autograd.grad(out.sum(), xb)[0]
        gxs.append((g * xb).abs().sum(1).detach().cpu().numpy())
    return np.concatenate(gxs)


def boot_ci(v, n=2000, seed=0):
    rs = np.random.RandomState(seed)
    b = rs.choice(v, (n, len(v)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    rep = {"domains": {}, "leads": LEADS, "seeds": SEEDS,
           "note": "Split-S, scale=1000, agri-year prefix, 3-seed"}
    for dom in DOMAINS:
        print(f"\n===== {dom['name']} =====", flush=True)
        d = build(dom)
        vars_, V, grp = d["vars"], d["V"], [group_of(v) for v in d["vars"]]
        te_idx = np.where(d["te"])[0]
        if len(te_idx) > 3000:
            te_idx = np.random.RandomState(7).choice(te_idx, 3000, replace=False)
        x_te = torch.as_tensor(d["A_x"][te_idx], dtype=torch.float32, device=DEV)
        m_te = torch.as_tensor(d["A_m"][te_idx], dtype=torch.float32, device=DEV)
        s_te = torch.as_tensor(d["X_st"][te_idx], dtype=torch.float32, device=DEV)
        y_te = d["y"][te_idx]
        n_st = s_te.shape[1]
        dom_rep = {"label": dom["label"], "vars": vars_, "groups": grp,
                   "n_test": int(len(te_idx)), "attr": {}, "pdp": {}, "occlusion": {}}
        col_of = {g: [i for i, x in enumerate(grp) if x == g] for g in GROUP_ORDER}

        for lead in LEADS:
            Lt = d["AGRI"] - lead
            xs, ms, ss = x_te[:, :Lt], m_te[:, :Lt], s_te
            shares_seed, gabs_seed, pervar_seed = [], [], []
            preds_seed = {}
            for sd in SEEDS:
                mdl = make(load_ckpt(dom, lead, sd), V, n_st)
                gx = grad_once(mdl, xs, ms, ss)
                tot = gx.sum(1)                    # (n,)
                gsum = {g: float(gx[:, c].mean()) for g, c in col_of.items() if c}
                T_ = sum(gsum.values()) or 1.0
                shares_seed.append({g: v / T_ for g, v in gsum.items()})
                gabs_seed.append(gsum)
                pervar_seed.append({v: float(gx[:, i].mean()) for i, v in enumerate(vars_)})
                preds_seed[sd] = predict(mdl, xs, ms, ss)
                del mdl
            def agg(lst, sub=None):
                keys = lst[0].keys()
                out = {}
                for k in keys:
                    a = np.array([s[k] for s in lst])
                    out[k] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}
                return out
            dom_rep["attr"][str(lead)] = {
                "prefix_len": int(Lt),
                "group_share": agg(shares_seed),
                "group_abs_contrib": agg(gabs_seed),
                "per_var": agg(pervar_seed),
            }
            sh = dom_rep["attr"][str(lead)]["group_share"]
            print(f"  [attr] lead={lead:>2} " +
                  " ".join(f"{k}:{v['mean']*100:.1f}±{v['std']*100:.1f}" for k, v in sh.items()), flush=True)

            # ---- PDP（lead 16 / 0）----
            if lead in (16, 0):
                picks = []
                for target in ("ndvi", "prec", "tmax", "vpd"):
                    for i, v in enumerate(vars_):
                        lv = v.lower()
                        hit = (target == "ndvi" and "ndvi" in lv) or \
                              (target == "prec" and ("prec" in lv or "reference_et" in lv)) or \
                              (target == "tmax" and ("tmax" in lv or "t2m_max" in lv)) or \
                              (target == "vpd" and ("vpd" in lv or "vapor_pressure" in lv))
                        if hit:
                            picks.append((target, i)); break
                qs = (0.1, 0.3, 0.5, 0.7, 0.9)
                rs = np.random.RandomState(0)
                sub = rs.choice(len(te_idx), min(600, len(te_idx)), replace=False)
                xb, mb, sb = xs[sub], ms[sub], s_te[sub]
                for key, vi in picks:
                    vv = xb[:, :Lt, vi][mb[:, :Lt, vi] > 0.5].cpu().numpy()
                    if vv.size < 10:
                        continue
                    qv = np.quantile(vv, qs)
                    curves = []
                    for sd in SEEDS:
                        mdl = make(load_ckpt(dom, lead, sd), V, n_st)
                        cur = []
                        for q in qv:
                            xr = xb.clone()
                            xr[:, :Lt, vi] = float(q)
                            cur.append(float(np.exp(np.clip(predict(mdl, xr, mb, sb), -4, 4)).mean() * 1000))
                        curves.append(cur); del mdl
                    C = np.array(curves)
                    base = float(C.mean(1).mean())
                    dom_rep["pdp"].setdefault(key, {})[str(lead)] = {
                        "var": vars_[vi], "quantiles_z": [float(q) for q in qv],
                        "pred_kg_ha_mean": C.mean(0).tolist(),
                        "pred_kg_ha_std": C.std(0, ddof=1).tolist(),
                        "rel_range_pct": float((C.mean(0).max() - C.mean(0).min()) / max(base, 1e-6) * 100),
                    }
                    print(f"  [pdp ] lead={lead:>2} {key}({vars_[vi]}) range="
                          f"{dom_rep['pdp'][key][str(lead)]['rel_range_pct']:.1f}% "
                          f"trend={np.round(np.array(C.mean(0)), 0).astype(int).tolist()}", flush=True)

            # ---- 遮挡反事实（lead=16）----
            if lead == 16:
                ens = np.mean([np.exp(np.clip(p, -4, 4)) * 1000 for p in preds_seed.values()], 0)
                ape = np.abs(ens - y_te) / np.maximum(y_te, 1e-3)
                hi = np.argsort(-ape)[:max(20, int(0.05 * len(ape)))]
                occ_seed, occ_seed_hi = {}, {}
                for g, c in col_of.items():
                    if not c:
                        continue
                    m2 = ms.clone()
                    for ci in c:
                        m2[:, :Lt, ci] = 0.0
                    full, his = [], []
                    for sd in SEEDS:
                        mdl = make(load_ckpt(dom, lead, sd), V, n_st)
                        p0 = np.exp(np.clip(predict(mdl, xs, ms, ss), -4, 4)) * 1000
                        p1 = np.exp(np.clip(predict(mdl, xs, m2, ss), -4, 4)) * 1000
                        full.append(float(np.mean((p1 - p0) / np.maximum(p0, 1e-3)) * 100))
                        his.append(float(np.mean((p1[hi] - p0[hi]) / np.maximum(p0[hi], 1e-3)) * 100))
                        del mdl
                    occ_seed[g] = full; occ_seed_hi[g] = his
                dom_rep["occlusion"]["lead16"] = {
                    "n_test": int(len(te_idx)), "mean_ape_pct": float(ape.mean() * 100),
                    "n_hi_err": int(len(hi)), "mean_ape_hi_pct": float(ape[hi].mean() * 100),
                    "all_samples": {g: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                                        "ci95": boot_ci(np.array(v))} for g, v in occ_seed.items()},
                    "hi_err_subset": {g: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
                                      for g, v in occ_seed_hi.items()},
                }
                o = dom_rep["occlusion"]["lead16"]
                print(f"  [occl] lead=16 modelR2check meanAPE={o['mean_ape_pct']:.1f}% | " +
                      " ".join(f"{k}:{v['mean']:+.1f}±{v['std']:.1f}" for k, v in o["all_samples"].items()),
                      flush=True)

        rep["domains"][dom["name"]] = dom_rep

    jp = os.path.join(OUT, "xai_results.json")
    json.dump(rep, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n[saved] {jp}")


if __name__ == "__main__":
    main()
