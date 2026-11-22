# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
A' 模态消融 v2 —— 与 m4px_train2.py 完全同口径（agri-year 统一作物年 + 每 lead 独立模型）
  时序模态移除：X_ts[..., idx]=0 且 M_ts[..., idx]=0 -> 走 mask-aware 缺失通路（非伪观测）
  静态土壤移除：X_st[:, 2:] 用训练集均值填充（静态分支无 mask，置 0 为分布外极端值）
  经纬度(前 2 列)与 cloud_cover 恒定保留
模态分组：
  RS  : ndvi, lai_high, lai_low
  MET : 其余时序变量
  SOIL: X_st[:, 2:]
--drop: full | r(去RS) | m(去MET) | s(去土壤) | rm(去RS+MET) | rs(去RS+土壤) | ms(去MET+土壤)
用法:
  python m4px_ablate2.py --data D:\\acyd\\processed\\m3wf2_brazil_corn --crop brazil_corn \
         --group second --season_csv season_flag_brazil_corn.csv --protocol split_s --drop r --lead 8
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from m3_model import PhenoYieldNetLite

H_TABLE = {("brazil_soybean", "all"): 15,
           ("brazil_corn", "first"): 21, ("brazil_corn", "second"): 35, ("brazil_corn", "all"): 35,
           ("argentina_corn", "all"): 22}

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--crop", default="")
p.add_argument("--protocol", default="split_s", choices=["split_t", "split_s"])
p.add_argument("--group", default="all", choices=["all", "first", "second"])
p.add_argument("--h_end", type=int, default=0)
p.add_argument("--pre_weeks", type=int, default=13)
p.add_argument("--lead", type=int, required=True, help="被评估的单一提前期（前缀长度 = AGRI - lead）")
p.add_argument("--drop", default="full", choices=["full", "r", "m", "s", "rm", "rs", "ms"])
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=8e-4)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--seeds", default="43,44,45")
p.add_argument("--season_csv", default="")
p.add_argument("--tag", default="")
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()

DATA = args.data
CROP = args.crop or os.path.basename(DATA).replace("m3wf2_", "").replace("m3_", "")
CKPT = os.path.join(DATA, "ckpt"); os.makedirs(CKPT, exist_ok=True)
OUT_DIR = os.path.join(os.path.dirname(HERE), "output"); os.makedirs(OUT_DIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
seeds = [int(s) for s in args.seeds.split(",")]
H0 = args.h_end or H_TABLE[(CROP, args.group)]
H = H0; W = args.pre_weeks; AGRI = W + H
LD = args.lead
assert 0 <= LD < AGRI, f"lead 非法: {LD} vs AGRI={AGRI}"
Lt_eval = AGRI - LD

X_ts = np.load(os.path.join(DATA, "X_ts.npy")); M_ts = np.load(os.path.join(DATA, "M_ts.npy"))
X_st = np.load(os.path.join(DATA, "X_st.npy")); y = np.load(os.path.join(DATA, "y.npy"))
years = np.load(os.path.join(DATA, "years.npy")); reg_id = np.load(os.path.join(DATA, "reg_id.npy"))
ref_trend = np.load(os.path.join(DATA, "ref_trend.npy"))
meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
N, T, V = X_ts.shape
VARS = list(meta["vars"])

grp = None
if args.season_csv and os.path.exists(args.season_csv):
    import pandas as pd
    mm = pd.read_csv(args.season_csv)
    src = np.load(os.path.join(DATA_ROOT, "processed", f"{CROP}.npz"), allow_pickle=True)
    nm = np.unique(src["regions"])
    flag = pd.Series(nm).map(mm.set_index("admin_level_2")["second"]).fillna(False).astype(bool).to_numpy()
    grp = flag[reg_id]

if args.protocol == "split_t":
    tr_m = years <= meta["train_end"]
    va_m = (years > meta["train_end"]) & (years <= meta["val_end"])
    te_m = years > meta["val_end"]
    target_all, scale, tname = np.load(os.path.join(DATA, "tgt_trend.npy")), ref_trend, "log(y/ref_trend)"
else:
    rng0 = np.random.RandomState(42)
    u = np.unique(reg_id); perm = rng0.permutation(len(u))
    n_tr = int(round(0.7 * len(u))); n_va = int(round(0.15 * len(u)))
    tr_m = np.isin(reg_id, u[perm[:n_tr]]); va_m = np.isin(reg_id, u[perm[n_tr:n_tr + n_va]])
    te_m = np.isin(reg_id, u[perm[n_tr + n_va:]])
    target_all, scale, tname = np.load(os.path.join(DATA, "tgt_s.npy")), np.full(N, 1000.0, np.float32), "log(y/1000)"

if args.group != "all":
    assert grp is not None, "--group 需要 --season_csv"
    want = (args.group == "second")
    tr_m &= (grp == want); va_m &= (grp == want); te_m &= (grp == want)

# ---------- 模态消融 ----------
RS = [v for v in ("ndvi", "lai_high", "lai_low") if v in VARS]
KEEP_ALWAYS = ["cloud_cover"]
MET = [v for v in VARS if v not in RS and v not in KEEP_ALWAYS]
DROP_RS = {"r", "rm", "rs"}
DROP_MET = {"m", "rm", "ms"}
DROP_SOIL = {"s", "rs", "ms"}
keep_rs = args.drop not in DROP_RS
keep_met = args.drop not in DROP_MET
keep_soil = args.drop not in DROP_SOIL
X_ts = X_ts.copy(); M_ts = M_ts.copy(); X_st = X_st.copy()
drop_vars = []
if not keep_rs: drop_vars += RS
if not keep_met: drop_vars += MET
if drop_vars:
    ii = [VARS.index(v) for v in drop_vars]
    X_ts[:, :, ii] = 0.0; M_ts[:, :, ii] = 0.0
N_SOIL_START = 2
if not keep_soil:
    X_st[:, N_SOIL_START:] = X_st[tr_m][:, N_SOIL_START:].mean(axis=0)[None, :]
kept_ts = [v for v in VARS if v not in drop_vars]
print(f"[ablate {args.drop}] {CROP}|{args.group}|{args.protocol}|H={H} AGRI={AGRI} lead={LD} Lt={Lt_eval} "
      f"kept_ts={len(kept_ts)}/{V} soil={'ON' if keep_soil else 'OFF(mean-fill)'}", flush=True)
print(f"  vars={kept_ts}", flush=True)

# ---- agri-year A = [Y-1 w(53-W)..w52] + [Y w1..wH] ----
A_x = np.zeros((N, AGRI, V), np.float32); A_m = np.zeros((N, AGRI, V), np.float32)
A_x[:, W:, :] = X_ts[:, :H, :]; A_m[:, W:, :] = M_ts[:, :H, :]
row_of = {(int(reg_id[i]), int(years[i])): i for i in range(N)}
pidx = np.array([row_of.get((int(reg_id[i]), int(years[i]) - 1), -1) for i in range(N)])
ok = pidx >= 0
A_x[ok, :W, :] = X_ts[pidx[ok]][:, 52 - W:52, :]
A_m[ok, :W, :] = M_ts[pidx[ok]][:, 52 - W:52, :]

g32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32).to(DEV)
gl = lambda a: torch.as_tensor(a, dtype=torch.long).to(DEV)
Xg, Mg, Sg, yg = g32(A_x), g32(A_m), g32(X_st), g32(y)
scale_g, tgt_g = g32(scale), g32(target_all)
idx_tr = gl(np.where(tr_m)[0]); idx_va = gl(np.where(va_m)[0]); idx_te = gl(np.where(te_m)[0])
print(f"[split:{args.protocol}] {tname} train={int(tr_m.sum())} val={int(va_m.sum())} test={int(te_m.sum())}", flush=True)


@torch.no_grad()
def predict(model, idx, Lt, bs=4096):
    model.eval(); outs = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        out, _ = model(Xg[b][:, :Lt], Mg[b][:, :Lt], Sg[b])
        outs.append(out.float())
    return torch.cat(outs)


def metrics(pred_log, idx):
    yt = yg[idx]
    yp = torch.exp(torch.as_tensor(pred_log, dtype=torch.float32, device=DEV).clamp(-4.0, 4.0)) * scale_g[idx]
    r2 = 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    ape = (yp - yt).abs() / yt.clamp(min=1e-3) * 100
    return {"R2": float(r2), "RMSE": float(torch.sqrt(((yt - yp) ** 2).mean())),
            "MAPE": float(ape.mean()), "MedAPE": float(ape.median()),
            "wMAPE": float((yp - yt).abs().sum() / yt.sum() * 100), "n": int(len(idx))}


if args.smoke:
    torch.manual_seed(seeds[0])
    model = PhenoYieldNetLite(V, X_st.shape[1], ch=128, dropout=args.dropout).to(DEV)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    for ep in range(args.smoke):
        model.train(); pm = idx_tr[torch.randperm(len(idx_tr), device=DEV)]
        for i in range(0, len(pm), args.batch):
            b = pm[i:i + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, _ = model(Xg[b][:, :Lt_eval], Mg[b][:, :Lt_eval], Sg[b])
                loss = F.smooth_l1_loss(out.float(), tgt_g[b], beta=0.5)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        print(f"  [smoke ep{ep+1}] ok", flush=True)
    m = metrics(predict(model, idx_te, Lt_eval).cpu().numpy(), idx_te)
    print(f"  [smoke] R2={m['R2']:+.4f}"); sys.exit(0)

test_preds, seed_hist = [], []
for sd in seeds:
    print(f"\n[seed {sd}] drop={args.drop} ================", flush=True)
    torch.manual_seed(sd); np.random.seed(sd)
    model = PhenoYieldNetLite(V, X_st.shape[1], ch=128, dropout=args.dropout).to(DEV)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    spe = int(np.ceil(len(idx_tr) / args.batch)); total = spe * args.epochs; warm = spe * 3

    def lr_lambda(step, _w=warm, _t=total):
        if step < _w: return (step + 1) / _w
        return 0.5 * (1 + np.cos(np.pi * min((step - _w) / max(_t - _w, 1), 1.0)))
    sched = LambdaLR(opt, lr_lambda)
    ck = os.path.join(CKPT, f"m4pxv2abl_{CROP}_{args.group}_{args.protocol}_H{H}_{args.drop}_L{LD}{args.tag}_s{sd}.pt")
    best = {"R2": -1e9, "ep": -1}; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); pm = idx_tr[torch.randperm(len(idx_tr), device=DEV)]
        tot, nb = 0.0, 0
        for i in range(0, len(pm), args.batch):
            b = pm[i:i + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, _ = model(Xg[b][:, :Lt_eval], Mg[b][:, :Lt_eval], Sg[b])
                loss = F.smooth_l1_loss(out.float(), tgt_g[b], beta=0.5)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        vr = metrics(predict(model, idx_va, Lt_eval).cpu().numpy(), idx_va)
        flag = ""
        if vr["R2"] > best["R2"]:
            best = {"R2": vr["R2"], "ep": ep}; torch.save(model.state_dict(), ck); flag = " *"
        print(f"  ep{ep:>3}/{args.epochs} loss={tot/nb:.4f} val_R2={vr['R2']:.4f} {time.time()-t0:.0f}s{flag}", flush=True)
        if ep - best["ep"] >= args.patience:
            print(f"  [early stop] best ep={best['ep']}", flush=True); break
    model.load_state_dict(torch.load(ck))
    pr = predict(model, idx_te, Lt_eval).cpu().numpy()
    test_preds.append(pr)
    m = metrics(pr, idx_te)
    print(f"  TEST R2={m['R2']:+.4f} RMSE={m['RMSE']:.1f} MedAPE={m['MedAPE']:.1f}%", flush=True)
    seed_hist.append({"seed": sd, "best_ep": best["ep"], "test": {k: m[k] for k in ("R2", "RMSE", "MedAPE")}})

ens = np.mean(test_preds, 0)
mt = metrics(ens, idx_te)
sd_std = float(np.std([metrics(pp, idx_te)["R2"] for pp in test_preds]))
print(f"[ENS] drop={args.drop} lead={LD} R2={mt['R2']:+.4f} (±{sd_std:.4f}) MedAPE={mt['MedAPE']:.1f}%", flush=True)

# 逐样本落盘（供配对检验）
_idx_np = idx_te.cpu().numpy(); _sc = scale[_idx_np].astype(np.float64)
np.savez(os.path.join(CKPT, f"m4pxv2abl_pred_{CROP}_{args.group}_{args.protocol}_H{H}_{args.drop}_L{LD}{args.tag}.npz"),
         pred=np.exp(np.clip(ens.astype(np.float64), -4, 4)) * _sc,
         pred_seed=np.stack([np.exp(np.clip(pp.astype(np.float64), -4, 4)) * _sc for pp in test_preds], 0),
         y=y[_idx_np].astype(np.float64), idx=_idx_np)

res = {"crop": CROP, "group": args.group, "protocol": args.protocol, "drop": args.drop,
       "target": tname, "H": H, "W": W, "AGRI": AGRI, "lead": LD, "prefix_len": Lt_eval,
       "seeds": seeds, "kept_vars": kept_ts, "n_kept_vars": len(kept_ts), "soil_kept": bool(keep_soil),
       "split_sizes": {"train": int(tr_m.sum()), "val": int(va_m.sum()), "test": int(te_m.sum())},
       "test_ensemble": mt, "R2_seed_std": sd_std,
       "seed_R2": [metrics(pp, idx_te)["R2"] for pp in test_preds], "per_seed": seed_hist}
jp = os.path.join(OUT_DIR, f"m4pxv2abl_{CROP}_{args.group}_{args.protocol}_H{H}_{args.drop}_L{LD}{args.tag}.json")
json.dump(res, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"[saved] {jp}", flush=True)
