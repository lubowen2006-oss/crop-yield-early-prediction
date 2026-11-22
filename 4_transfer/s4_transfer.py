# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
S4 跨数据集实验：ACYD(南美玉米) <-> CY-Bench(US maize)
------------------------------------------------------------------
数据: output/s4/u_*.npz（7 通道 / 52 周 / NDVI 峰值锚定 w13）
实验:
  exp1  zero-shot  ACYD -> CYB
  exp2  zero-shot  CYB  -> ACYD
  exp3a joint      ACYD + CYB，带 domain embedding
  exp3b joint      ACYD + CYB，无 domain embedding（对照）
  exp3c few-shot   源域预训练 -> 目标域 10% 微调
评估: 目标域 GroupKFold(按 region)，指标 R2 / RMSE / MAE / r（原始 t/ha 尺度）
y 变换: 域内 log(y) z-score（每组折用非测试折统计，无标签泄露）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))        # temp/ 以导入 m3_model
from m3_model import StaticEncoder, TSEncoder, count_params

ROOT = WORK_ROOT
S4 = os.path.join(ROOT, "output", "s4")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NCH = 7


class TransNet(nn.Module):
    def __init__(self, n_var, n_st, ch=128, dropout=0.1, use_dom=True, n_dom=2, d_dim=16):
        super().__init__()
        self.ts = TSEncoder(n_var, ch, dropout)
        self.st = StaticEncoder(n_st, ch, dropout)
        self.use_dom = use_dom
        d = self.ts.out_dim + self.st.out_dim + (d_dim if use_dom else 0)
        if use_dom:
            self.emb = nn.Embedding(n_dom, d_dim)
        self.head = nn.Sequential(
            nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x_ts, m_ts, x_st, dom=None):
        a, _ = self.ts(x_ts, m_ts)
        b = self.st(x_st)
        if self.use_dom:
            e = self.emb(dom if dom is not None else torch.zeros(x_ts.shape[0], dtype=torch.long, device=x_ts.device))
            b = torch.cat([b, e], dim=-1)
        return self.head(torch.cat([a, b], dim=-1)).squeeze(-1)


def load(name):
    z = np.load(os.path.join(S4, f"u_{name}.npz"), allow_pickle=True)
    return dict(X=z["X_ts"].astype(np.float32), M=z["mask"].astype(np.float32),
                S=z["X_static"].astype(np.float32), y=z["y"].astype(np.float32),
                reg=z["region"].astype(str), year=z["year"].astype(np.int32), name=name)


def prep(d, W, fit_mask=None):
    """截断前 W 周 + 通道 z-score（统计来自 fit_mask 指定的样本，默认全体）"""
    idx = np.ones(len(d["y"]), bool) if fit_mask is None else fit_mask
    X, M = d["X"][:, :W, :], d["M"][:, :W, :]
    mu = np.zeros(NCH, np.float32); sd = np.ones(NCH, np.float32)
    for c in range(NCH):
        v = X[idx, :, c][M[idx, :, c] > 0]
        if v.size > 50:
            mu[c], sd[c] = float(v.mean()), float(v.std())
    Xn = np.clip((X - mu[None, None, :]) / sd[None, None, :], -5, 5) * M
    S = d["S"][idx]
    smu, ssd = S.mean(0), S.std(0) + 1e-6
    Sn = np.clip((d["S"] - smu) / ssd, -5, 5)
    return Xn.astype(np.float32), M.astype(np.float32), Sn.astype(np.float32)


def ts(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).to(DEV)


def metrics(pred, true):
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    ss = ((true - true.mean()) ** 2).sum()
    r2 = 1 - ((true - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    rmse = float(np.sqrt(((true - pred) ** 2).mean()))
    mae = float(np.abs(true - pred).mean())
    r = float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 0 else float("nan")
    mape = float(np.median(np.abs((pred - true) / np.maximum(true, 1e-6))) * 100)
    return dict(R2=round(r2, 4), RMSE=round(rmse, 3), MAE=round(mae, 3),
                r=round(r, 4), MAPE_med=round(mape, 2), n=int(len(true)))


def train_one(tr, va, W, use_dom, n_dom, epochs=24, bs=768, lr=8e-4, patience=6, seed=43,
              dom_tr=None, dom_va=None, dom_te=None, te=None, verbose=False):
    """tr/va/te: dict of Xn, M, Sn, yz；返回训练好的模型"""
    torch.manual_seed(seed); np.random.seed(seed)
    n_var = tr["X"].shape[2]
    m = TransNet(n_var, tr["S"].shape[1], use_dom=use_dom, n_dom=n_dom).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.HuberLoss(delta=0.5)

    def batch(d, dom_id):
        return (ts(d["X"]), ts(d["M"]), ts(d["S"]),
                ts(d["yz"]), (torch.full((len(d["yz"]),), dom_id, dtype=torch.long, device=DEV)
                              if use_dom else None))

    Xtr, Mtr, Str, ytr, Dtr = batch(tr, dom_tr)
    Xva, Mva, Sva, yva, Dva = batch(va, dom_va)
    n = len(ytr)
    best, best_ep, bad = 1e9, 0, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            out = m(Xtr[b], Mtr[b], Str[b], Dtr[b] if use_dom else None)
            loss = lossf(out, ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        sch.step()
        m.eval()
        with torch.no_grad():
            pv = m(Xva, Mva, Sva, Dva if use_dom else None)
            vl = float(torch.nn.functional.l1_loss(pv, yva))
        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep, 0
            sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 5 == 0:
            print(f"    ep{ep} valL1={vl:.4f}", flush=True)
    m.load_state_dict(sd)
    m.eval()
    return m


def predict(m, d, use_dom, dom_id, bs=4096):
    X, M, S = ts(d["X"]), ts(d["M"]), ts(d["S"])
    D = torch.full((len(X),), dom_id, dtype=torch.long, device=DEV) if use_dom else None
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(m(X[i:i + bs], M[i:i + bs], S[i:i + bs],
                         D[i:i + bs] if use_dom else None).cpu().numpy())
    return np.concatenate(out)


def make_yz(y, idx):
    lv = np.log(np.maximum(y[idx], 1e-3))
    mu, sd = float(lv.mean()), float(lv.std() + 1e-6)
    return (np.log(np.maximum(y, 1e-3)) - mu) / sd, mu, sd


def slice_d(Xn, M, Sn, yz, sel):
    return dict(X=Xn[sel], M=M[sel], S=Sn[sel], yz=yz[sel])


def run_pair(src, tgt, W, exp, nfold=5, seed=43, few=0.1, verbose=False):
    """exp: zero / joint_dom / joint_nodom / fewshot"""
    t0 = time.time()
    folds = list(GroupKFold(n_splits=nfold).split(tgt["y"], groups=tgt["reg"]))
    Xs, Ms, Ss = prep(src, W)
    ys, _, _ = make_yz(src["y"], np.ones(len(src["y"]), bool))
    Xt, Mt, St = prep(tgt, W)
    res = []
    for k, (tri, tei) in enumerate(folds):
        # 目标域 y 标准化：只用训练折（无标签泄露）
        yz_t, _, _ = make_yz(tgt["y"], tri)
        # 目标域内部再切验证集（按 region 组）
        u_reg = np.unique(tgt["reg"][tri])
        rng = np.random.RandomState(seed + k)
        perm = rng.permutation(len(u_reg))
        nv = max(1, int(round(0.15 * len(u_reg))))
        va_reg = set(u_reg[perm[:nv]])
        vam = np.array([r in va_reg for r in tgt["reg"][tri]])
        tr_i, va_i = tri[~vam], tri[vam]

        d_src_tr = slice_d(Xs, Ms, Ss, ys, np.ones(len(ys), bool))
        d_tgt_tr = slice_d(Xt, Mt, St, yz_t, tr_i)
        d_tgt_va = slice_d(Xt, Mt, St, yz_t, va_i)
        d_tgt_te = slice_d(Xt, Mt, St, yz_t, tei)

        if exp == "indomain":
            # 域内 CV 上界：训练折再划 val，绝不含测试折
            d_tr = slice_d(Xt, Mt, St, yz_t, tr_i); d_va = slice_d(Xt, Mt, St, yz_t, va_i)
            m = train_one(d_tr, d_va, W, False, 1, seed=seed, verbose=verbose)
            pz = predict(m, d_tgt_te, False, 0)
        elif exp == "zero":
            # 源域内切验证
            u_s = np.unique(src["reg"]); rng2 = np.random.RandomState(seed + k)
            p2 = rng2.permutation(len(u_s)); nvs = max(1, int(round(0.15 * len(u_s))))
            sm = np.array([r in set(u_s[p2[:nvs]]) for r in src["reg"]])
            tr_d = slice_d(Xs, Ms, Ss, ys, ~sm); va_d = slice_d(Xs, Ms, Ss, ys, sm)
            m = train_one(tr_d, va_d, W, False, 1, seed=seed, verbose=verbose)
            pz = predict(m, d_tgt_te, False, 0)
        elif exp in ("joint_dom", "joint_nodom"):
            use_dom = exp == "joint_dom"
            dtr = dict(X=np.concatenate([d_src_tr["X"], d_tgt_tr["X"]]),
                       M=np.concatenate([d_src_tr["M"], d_tgt_tr["M"]]),
                       S=np.concatenate([d_src_tr["S"], d_tgt_tr["S"]]),
                       yz=np.concatenate([d_src_tr["yz"], d_tgt_tr["yz"]]))
            dva = d_tgt_va
            nd = 0 if use_dom else 1
            m = train_one(dtr, dva, W, use_dom, 2, seed=seed, dom_tr=1, dom_va=1, verbose=verbose)
            pz = predict(m, d_tgt_te, use_dom, 1)
        elif exp == "fewshot":
            u_s = np.unique(src["reg"]); rng2 = np.random.RandomState(seed + k)
            p2 = rng2.permutation(len(u_s)); nvs = max(1, int(round(0.15 * len(u_s))))
            sm = np.array([r in set(u_s[p2[:nvs]]) for r in src["reg"]])
            tr_d = slice_d(Xs, Ms, Ss, ys, ~sm); va_d = slice_d(Xs, Ms, Ss, ys, sm)
            m = train_one(tr_d, va_d, W, False, 1, seed=seed, verbose=verbose)
            # 目标域 few-shot 微调
            rng3 = np.random.RandomState(seed + k + 100)
            sub = rng3.choice(len(tr_i), max(1, int(few * len(tr_i))), replace=False)
            d_fs = slice_d(Xt, Mt, St, yz_t, tr_i[sub])
            for gp in m.parameters():
                gp.requires_grad = True
            m2 = train_one(d_fs, d_tgt_va, W, False, 1, epochs=12, lr=3e-4, patience=4,
                           seed=seed, verbose=verbose)
            pz = predict(m2, d_tgt_te, False, 0)
        else:
            raise ValueError(exp)

        yz_full, mu, sd = make_yz(tgt["y"], tri)
        pred = np.exp(pz * sd + mu)
        res.append(metrics(pred, tgt["y"][tei]))
        if verbose:
            print(f"   fold{k} {res[-1]}", flush=True)
    agg = {m_: round(float(np.nanmean([x[m_] for x in res])), 4)
           for m_ in ("R2", "RMSE", "MAE", "r", "MAPE_med")}
    agg["n"] = int(np.sum([x["n"] for x in res]))
    agg["folds"] = res
    agg["sec"] = round(time.time() - t0, 1)
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--W", type=int, default=24)
    p.add_argument("--exp", default="all")
    p.add_argument("--nfold", type=int, default=5)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out", default="")
    p.add_argument("--verbose", type=int, default=0)
    a = p.parse_args()
    print(f"DEV={DEV} W={a.W} exp={a.exp}", flush=True)

    # 玉米-玉米 受控跨域对
    ac = load("argentina_corn")
    br = load("brazil_corn")
    acyd = dict(X=np.concatenate([ac["X"], br["X"]]), M=np.concatenate([ac["M"], br["M"]]),
                S=np.concatenate([ac["S"], br["S"]]), y=np.concatenate([ac["y"], br["y"]]),
                reg=np.concatenate([ac["reg"], br["reg"]]),
                year=np.concatenate([ac["year"], br["year"]]), name="acyd_corn")
    # 下采样到 60k 以控制时长，按 region 分层
    rng = np.random.RandomState(0)
    if len(acyd["y"]) > 60000:
        n0 = len(acyd["y"])
        u = np.unique(acyd["reg"])
        per = max(1, 60000 // len(u))
        pick = []
        for r in u:
            ii = np.where(acyd["reg"] == r)[0]
            pick.append(rng.choice(ii, min(per, len(ii)), replace=False))
        sel = np.sort(np.concatenate(pick))
        acyd = {k: (v[sel] if (isinstance(v, np.ndarray) and len(v) == n0) else v)
                for k, v in acyd.items()}
    cyb = load("cyb_maize_us")
    print(f"ACYD-corn n={len(acyd['y'])} reg={len(set(acyd['reg']))} y_med={np.median(acyd['y']):.2f}", flush=True)
    print(f"CYB-maize  n={len(cyb['y'])} reg={len(set(cyb['reg']))} y_med={np.median(cyb['y']):.2f}", flush=True)

    exps = ["zero", "joint_dom", "joint_nodom", "fewshot"] if a.exp == "all" else a.exp.split(",")
    out = {"W": a.W, "seed": a.seed, "nfold": a.nfold, "runs": {}}
    for src, tgt, tag in [(acyd, cyb, "ACYD2CYB"), (cyb, acyd, "CYB2ACYD")]:
        for e in exps:
            key = f"{tag}|{e}|W{a.W}"
            print(f"\n>> {key}", flush=True)
            r = run_pair(src, tgt, a.W, e, a.nfold, a.seed,
                         few=0.1, verbose=bool(a.verbose))
            out["runs"][key] = r
            print(f"   {key}: R2={r['R2']:.4f} RMSE={r['RMSE']:.3f} r={r['r']:.4f} "
                  f"MAPE={r['MAPE_med']:.1f}%  ({r['sec']}s)", flush=True)

    op = a.out or os.path.join(S4, f"s4_exp_W{a.W}_s{a.seed}.json")
    old = {}
    if os.path.exists(op):
        try:
            old = json.load(open(op, encoding="utf-8")).get("runs", {})
        except Exception:
            old = {}
    old.update(out["runs"])
    out["runs"] = old
    json.dump(out, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n[saved]", op, flush=True)
    for k, v in sorted(old.items()):
        print(f"  {k:44s} R2={v['R2']:+.4f} RMSE={v['RMSE']:6.3f} r={v['r']:+.4f}")


if __name__ == "__main__":
    main()
