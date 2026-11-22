# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
A' 主实验 v2：统一作物年 agri-year 前缀截断（真正的 season-complete lead 曲线）
------------------------------------------------------------
agri-year 定义：上一年 w(53-W)..w52 + 目标年 w1..wH，共 AGRI_LEN = W+H 周
  * W 默认 13（上一年 10-12 月，南半球播种期）
  * H = 主/末季收获完成周（目标年内）
  * lead=k  =>  可用数据截至 agri 第 (AGRI_LEN-k) 周，即取前 AGRI_LEN-k 周
     （lead 越大信息越少，这才是提前期）
  * 训练时随机前缀长度做增强，使单模型可评估任意 lead
用法:
  python m4px_train2.py --data D:\\acyd\\processed\\m3wf2_brazil_corn --crop brazil_corn --group second --season_csv season_flag_brazil_corn.csv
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
from m3_model import PhenoYieldNetLite, count_params

H_TABLE = {("brazil_soybean", "all"): 15,
           ("brazil_corn", "first"): 21, ("brazil_corn", "second"): 35, ("brazil_corn", "all"): 35,
           ("argentina_corn", "all"): 22}

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--crop", default="")
p.add_argument("--protocol", default="split_t", choices=["split_t", "split_s"])
p.add_argument("--group", default="all", choices=["all", "first", "second"])
p.add_argument("--h_end", type=int, default=0)
p.add_argument("--h_shift", type=int, default=0)
p.add_argument("--pre_weeks", type=int, default=13, help="agri-year 上一年回溯周数 W")
p.add_argument("--leads", default="16,12,8,4,2,0")
p.add_argument("--win_min", type=int, default=8)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=8e-4)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--seeds", default="43,44,45")
p.add_argument("--season_csv", default="")
p.add_argument("--tag", default="")
p.add_argument("--lead_fixed", type=int, default=-1,
               help=">=0 时每个 lead 专用模型：训练前缀长度固定=AGRI-lead，val 用同 lead 选模")
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()

DATA = args.data
CROP = args.crop or os.path.basename(DATA).replace("m3wf2_", "").replace("m3_", "")
CKPT = os.path.join(DATA, "ckpt"); os.makedirs(CKPT, exist_ok=True)
OUT_DIR = os.path.join(os.path.dirname(HERE), "output"); os.makedirs(OUT_DIR, exist_ok=True)
LEADS = sorted({int(x) for x in args.leads.split(",")}, reverse=True)
FIX_LT = -1
if args.lead_fixed >= 0:
    LEADS = [args.lead_fixed]
    FIX_LT = None  # 占位，H 确定后再算
VAL_LEAD = args.lead_fixed if args.lead_fixed >= 0 else 4
DEV = "cuda" if torch.cuda.is_available() else "cpu"
seeds = [int(s) for s in args.seeds.split(",")]

H0 = args.h_end or H_TABLE[(CROP, args.group)]
H = H0 + args.h_shift
W = args.pre_weeks
AGRI = W + H
assert 1 <= W <= 52 and 1 <= H <= 52, f"非法 H/W: H={H} W={W}"
assert max(LEADS) < AGRI, f"lead 超出 agri-year 长度: max_lead={max(LEADS)} AGRI={AGRI}"
if FIX_LT is None:
    FIX_LT = AGRI - args.lead_fixed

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

# ---- agri-year 全序列 A = [Y-1 w(53-W)..w52] + [Y w1..wH] ----
A_x = np.zeros((N, AGRI, V), np.float32); A_m = np.zeros((N, AGRI, V), np.float32)
A_x[:, W:, :] = X_ts[:, :H, :]; A_m[:, W:, :] = M_ts[:, :H, :]
row_of = {(int(reg_id[i]), int(years[i])): i for i in range(N)}
pidx = np.array([row_of.get((int(reg_id[i]), int(years[i]) - 1), -1) for i in range(N)])
ok = pidx >= 0
A_x[ok, :W, :] = X_ts[pidx[ok]][:, 52 - W:52, :]
A_m[ok, :W, :] = M_ts[pidx[ok]][:, 52 - W:52, :]
pre_rate = float(ok[tr_m].mean()) if tr_m.sum() else float(ok.mean())

g32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32).to(DEV)
gl = lambda a: torch.as_tensor(a, dtype=torch.long).to(DEV)
Xg, Mg, Sg, yg = g32(A_x), g32(A_m), g32(X_st), g32(y)
scale_g, tgt_g = g32(scale), g32(target_all)
idx_tr = gl(np.where(tr_m)[0]); idx_va = gl(np.where(va_m)[0]); idx_te = gl(np.where(te_m)[0])
print(f"[{CROP}|{args.protocol}|{args.group}] H={H} W={W} AGRI={AGRI} leads={LEADS} "
      f"train={int(tr_m.sum())} val={int(va_m.sum())} test={int(te_m.sum())} 上年可得={pre_rate*100:.1f}%", flush=True)
print("  lead->前缀长度: " + " ".join(f"{ld}:{AGRI-ld}" for ld in LEADS), flush=True)


@torch.no_grad()
def predict(model, idx, lead, bs=4096):
    model.eval(); outs = []; Lt = AGRI - lead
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


def subgroup_r2(pl, idx):
    if grp is None or args.group != "all": return {}
    gi = grp[idx.cpu().numpy()]; out = {}
    for name, sel in (("second", gi), ("first", ~gi)):
        if sel.sum() < 30: continue
        sub = torch.as_tensor(np.where(sel)[0], device=DEV)
        out[name] = metrics(pl[sub], idx[sub])["R2"]
    return out


def run_train(epochs, tag=""):
    torch.manual_seed(seeds[0])
    model = PhenoYieldNetLite(V, X_st.shape[1], ch=128, dropout=args.dropout).to(DEV)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    for ep in range(epochs):
        model.train(); pm = idx_tr[torch.randperm(len(idx_tr), device=DEV)]
        for i in range(0, len(pm), args.batch):
            b = pm[i:i + args.batch]
            Lt = FIX_LT if FIX_LT > 0 else int(np.random.randint(args.win_min, AGRI + 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, _ = model(Xg[b][:, :Lt], Mg[b][:, :Lt], Sg[b])
                loss = F.smooth_l1_loss(out.float(), tgt_g[b], beta=0.5)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


if args.smoke:
    model = run_train(args.smoke)
    for ld in LEADS:
        m = metrics(predict(model, idx_te, ld).cpu().numpy(), idx_te)
        print(f"  [smoke] lead={ld:>2}w Lt={AGRI-ld:>2} R2={m['R2']:+.4f}")
    print("[smoke] ok"); sys.exit(0)

lead_pred = {ld: [] for ld in LEADS}
seed_hist = []
for sd in seeds:
    print(f"\n[seed {sd}] {CROP} {args.protocol} {args.group} H={H} ================", flush=True)
    torch.manual_seed(sd); np.random.seed(sd)
    model = PhenoYieldNetLite(V, X_st.shape[1], ch=128, dropout=args.dropout).to(DEV)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    spe = int(np.ceil(len(idx_tr) / args.batch)); total = spe * args.epochs; warm = spe * 3

    def lr_lambda(step, _w=warm, _t=total):
        if step < _w: return (step + 1) / _w
        return 0.5 * (1 + np.cos(np.pi * min((step - _w) / max(_t - _w, 1), 1.0)))
    sched = LambdaLR(opt, lr_lambda)
    ck = os.path.join(CKPT, f"m4pxv2_{CROP}_{args.group}_{args.protocol}_H{H}{args.tag}_L{args.lead_fixed}_s{sd}.pt")
    best = {"R2": -1e9, "ep": -1}; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); pm = idx_tr[torch.randperm(len(idx_tr), device=DEV)]
        tot, nb = 0.0, 0
        for i in range(0, len(pm), args.batch):
            b = pm[i:i + args.batch]
            Lt = FIX_LT if FIX_LT > 0 else int(np.random.randint(args.win_min, AGRI + 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, _ = model(Xg[b][:, :Lt], Mg[b][:, :Lt], Sg[b])
                loss = F.smooth_l1_loss(out.float(), tgt_g[b], beta=0.5)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        vr = metrics(predict(model, idx_va, VAL_LEAD).cpu().numpy(), idx_va)
        flag = ""
        if vr["R2"] > best["R2"]:
            best = {"R2": vr["R2"], "ep": ep}; torch.save(model.state_dict(), ck); flag = " *"
        print(f"  ep{ep:>3}/{args.epochs} loss={tot/nb:.4f} val_R2(lead{VAL_LEAD})={vr['R2']:.4f} {time.time()-t0:.0f}s{flag}", flush=True)
        if ep - best["ep"] >= args.patience:
            print(f"  [early stop] best ep={best['ep']}"); break
    model.load_state_dict(torch.load(ck))
    for ld in LEADS:
        pr = predict(model, idx_te, ld).cpu().numpy()
        lead_pred[ld].append(pr)
        m = metrics(pr, idx_te)
        sg = subgroup_r2(torch.as_tensor(pr, device=DEV), idx_te)
        print(f"  lead={ld:>2}w Lt={AGRI-ld:>2} TEST R2={m['R2']:+.4f} RMSE={m['RMSE']:.1f} "
              f"MedAPE={m['MedAPE']:.1f}% " + " ".join(f"{k}={v:.3f}" for k, v in sg.items()), flush=True)
    seed_hist.append({"seed": sd, "best_ep": best["ep"]})

lead_curve = {}
for ld in LEADS:
    ens = np.mean(lead_pred[ld], 0)
    m = metrics(ens, idx_te)
    sd_std = float(np.std([metrics(pp, idx_te)["R2"] for pp in lead_pred[ld]]))
    sg = subgroup_r2(torch.as_tensor(ens, device=DEV), idx_te)
    # ---- 逐样本预测落盘：供 paired bootstrap / 配对显著性检验 ----
    _idx_np = idx_te.cpu().numpy()
    _sc = scale[_idx_np].astype(np.float64)
    _yt = y[_idx_np].astype(np.float64)
    _ens_yp = np.exp(np.clip(ens.astype(np.float64), -4, 4)) * _sc
    _seed_yp = np.stack([np.exp(np.clip(pp.astype(np.float64), -4, 4)) * _sc
                         for pp in lead_pred[ld]], 0)
    _pp = os.path.join(CKPT, f"m4pxv2_pred_{CROP}_{args.group}_{args.protocol}"
                             f"_H{H}{args.tag}_L{args.lead_fixed}.npz")
    np.savez(_pp, pred=_ens_yp, pred_seed=_seed_yp, y=_yt, idx=_idx_np)
    print(f"  [pred saved] {_pp} n_test={len(_idx_np)}", flush=True)
    lead_curve[str(ld)] = {"R2": m["R2"], "RMSE": m["RMSE"], "MedAPE": m["MedAPE"], "wMAPE": m["wMAPE"],
                           "prefix_len": AGRI - ld, "R2_seed_std": sd_std,
                           "seed_R2": [metrics(pp, idx_te)["R2"] for pp in lead_pred[ld]],
                           "subgroup_R2": sg}
    print(f"[ENS] lead={ld:>2}w Lt={AGRI-ld:>2} R2={m['R2']:+.4f} (±{sd_std:.4f}) MedAPE={m['MedAPE']:.1f}% "
          + " ".join(f"{k}={v:.3f}" for k, v in sg.items()), flush=True)

res = {"crop": CROP, "protocol": args.protocol, "group": args.group, "target": tname,
       "H": H, "H_base": H0, "h_shift": args.h_shift, "W": W, "AGRI": AGRI,
       "leads": LEADS, "win_min": args.win_min, "seeds": seeds, "vars": VARS, "n_vars": V, "N": N,
       "split_sizes": {"train": int(tr_m.sum()), "val": int(va_m.sum()), "test": int(te_m.sum())},
       "pre_year_avail": pre_rate, "lead_curve": lead_curve, "per_seed": seed_hist}
jp = os.path.join(OUT_DIR, f"m4pxv2_lead_{CROP}_{args.group}_{args.protocol}_H{H}{args.tag}.json")
json.dump(res, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"[saved] {jp}")


