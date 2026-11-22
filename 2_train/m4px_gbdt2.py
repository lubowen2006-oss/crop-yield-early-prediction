# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
A' GBDT 公平对照 v2 —— 与 m4px_train2.py 完全同构的 agri-year 前缀窗口
  序列 A = [Y-1 w(53-W)..w52] + [Y w1..wH]，AGRI = W + H
  lead 对应前缀长度 Lt = AGRI - lead（与 NN 的模型输入窗口逐周一致）
  特征：手工时序统计（同 m4px_gbdt 的 build），拼接 X_st 静态变量
  目标/Split 与 NN 完全相同；LightGBM 600 轮单模型（无 seed 集成）
用法:
  python m4px_gbdt2.py --data D:\\acyd\\processed\\m3wf2_brazil_corn --crop brazil_corn \
         --group first --season_csv season_flag_brazil_corn.csv
"""
import argparse, json, os, time
import numpy as np
import lightgbm as lgb

H_TABLE = {("brazil_soybean", "all"): 15,
           ("brazil_corn", "first"): 21, ("brazil_corn", "second"): 35, ("brazil_corn", "all"): 35,
           ("argentina_corn", "all"): 22}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--crop", default="")
ap.add_argument("--group", default="all", choices=["all", "first", "second"])
ap.add_argument("--h_end", type=int, default=0)
ap.add_argument("--h_shift", type=int, default=0)
ap.add_argument("--pre_weeks", type=int, default=13, help="agri-year 上一年回溯周数 W，须与 NN 一致")
ap.add_argument("--leads", default="16,12,8,4,2,0")
ap.add_argument("--season_csv", default="")
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--rounds", type=int, default=600)
ap.add_argument("--seeds", default="43,44,45", help="多 seed bagging 集成，与 NN 一致")
ap.add_argument("--tag", default="")
A = ap.parse_args()

LEADS = sorted({int(x) for x in A.leads.split(",")}, reverse=True)
DATA = A.data
CROP = A.crop or os.path.basename(DATA).replace("m3wf2_", "").replace("m3_", "")
H0 = A.h_end or H_TABLE[(CROP, A.group)]
H = H0 + A.h_shift
W = A.pre_weeks
AGRI = W + H
assert 1 <= W <= 52 and 1 <= H <= 52, f"非法 H/W: H={H} W={W}"
assert max(LEADS) < AGRI, f"lead 超出 agri-year: max_lead={max(LEADS)} AGRI={AGRI}"
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output"))
os.makedirs(OUT, exist_ok=True)
CKPT = os.path.join(DATA, "ckpt"); os.makedirs(CKPT, exist_ok=True)
t0 = time.time()

X_ts = np.load(os.path.join(DATA, "X_ts.npy")); M_ts = np.load(os.path.join(DATA, "M_ts.npy"))
X_st = np.load(os.path.join(DATA, "X_st.npy")).astype(np.float32)
y = np.load(os.path.join(DATA, "y.npy")).astype(np.float64)
years = np.load(os.path.join(DATA, "years.npy")); reg = np.load(os.path.join(DATA, "reg_id.npy"))
ref_trend = np.load(os.path.join(DATA, "ref_trend.npy")).astype(np.float64)
tgt_s = np.load(os.path.join(DATA, "tgt_s.npy")).astype(np.float64)
tgt_trend = np.load(os.path.join(DATA, "tgt_trend.npy")).astype(np.float64)
meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
N, T, V = X_ts.shape

grp = None
if A.season_csv and os.path.exists(A.season_csv):
    import pandas as pd
    mm = pd.read_csv(A.season_csv)
    src = np.load(os.path.join(DATA_ROOT, "processed", f"{CROP}.npz"), allow_pickle=True)
    nm = np.unique(src["regions"])
    flag = pd.Series(nm).map(mm.set_index("admin_level_2")["second"]).fillna(False).astype(bool).to_numpy()
    grp = flag[reg]

# ---- agri-year 全序列 A = [Y-1 w(53-W)..w52] + [Y w1..wH] ----
A_x = np.zeros((N, AGRI, V), np.float32); A_m = np.zeros((N, AGRI, V), np.float32)
A_x[:, W:, :] = X_ts[:, :H, :]; A_m[:, W:, :] = M_ts[:, :H, :]
row_of = {(int(reg[i]), int(years[i])): i for i in range(N)}
pidx = np.array([row_of.get((int(reg[i]), int(years[i]) - 1), -1) for i in range(N)])
ok = pidx >= 0
A_x[ok, :W, :] = X_ts[pidx[ok]][:, 52 - W:52, :]
A_m[ok, :W, :] = M_ts[pidx[ok]][:, 52 - W:52, :]
print(f"[{CROP}|{A.group}] H={H} W={W} AGRI={AGRI} leads={LEADS} 上年可得={ok.mean()*100:.1f}%", flush=True)


def build(x, valid):
    """x/valid: (N, L, V) -> 手工时序统计特征"""
    n, L, v = x.shape
    w = np.arange(L, dtype=np.float32); wc = w - w.mean()
    denom = float((wc ** 2).sum()) if L > 1 else 1.0
    feats = []
    for f in range(v):
        vv = valid[:, :, f]
        sarr = np.where(vv, x[:, :, f], np.nan)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(sarr, 1); sd = np.nanstd(sarr, 1); mn = np.nanmin(sarr, 1); mx = np.nanmax(sarr, 1)
            qs = np.nanpercentile(sarr, [10, 50, 90], axis=1)
            sf = np.where(vv, sarr, 0.0); cnt = vv.sum(1).astype(np.float32)
            mv = sf.sum(1) / np.maximum(cnt, 1)
            slope = ((sf - mv[:, None]) * wc[None, :] * vv).sum(1) / denom
            pk = np.where(cnt > 0, np.nanargmax(np.where(vv, sarr, -np.inf), 1) / max(L - 1, 1), np.nan)
            blk = max(L // 4, 1)
            bs = []
            for k in range(4):
                sl = sarr[:, k * blk:(k + 1) * blk] if k < 3 else sarr[:, 3 * blk:]
                bs.append(np.nanmean(sl, 1) if sl.shape[1] > 0 else np.full(n, np.nan))
        for c in [m, sd, mn, mx, *qs, slope, pk, sd / np.maximum(np.abs(m), 1e-6), *bs, cnt]:
            feats.append(np.nan_to_num(c.astype(np.float32), nan=-999.0))
    return np.stack(feats, 1)


def r2(a, b): return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


def lgb_fit_ens(Xtr, ytr, Xte, seeds):
    """多 seed bagging 集成（log 空间平均），返回 (ens_pred, seed_std)"""
    preds = []
    for sd in seeds:
        p = dict(objective="regression", metric="l2", learning_rate=0.05, num_leaves=127,
                 min_data_in_leaf=80, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                 lambda_l2=1.0, verbose=-1, num_threads=A.threads, seed=sd, bagging_seed=sd,
                 feature_fraction_seed=sd, deterministic=True, force_row_wise=True)
        m = lgb.train(p, lgb.Dataset(Xtr, label=ytr), num_boost_round=A.rounds)
        preds.append(m.predict(Xte))
    P = np.stack(preds, 0)
    return P.mean(0), float(P.std(0).mean()), preds


tr_t = years <= meta["train_end"]; te_t = years > meta["val_end"]
rng0 = np.random.RandomState(42); u = np.unique(reg); perm = rng0.permutation(len(u))
n_tr = int(round(0.7 * len(u))); n_va = int(round(0.15 * len(u)))
trS = np.isin(reg, u[perm[:n_tr]]); teS = np.isin(reg, u[perm[n_tr + n_va:]])
if A.group != "all":
    want = (A.group == "second")
    tr_t &= (grp == want); te_t &= (grp == want); trS &= (grp == want); teS &= (grp == want)
idx_te_t = np.where(te_t)[0]; idx_te_s = np.where(teS)[0]
tg_s = np.log(np.maximum(y, 1) / 1000.0).astype(np.float64)
print(f"  train_t={tr_t.sum()} test_t={len(idx_te_t)} train_s={trS.sum()} test_s={len(idx_te_s)}", flush=True)

res = {}
SEEDS = [int(s) for s in A.seeds.split(",")]
for ld in LEADS:
    Lt = AGRI - ld
    Xf = build(A_x[:, :Lt, :], A_m[:, :Lt, :])
    X = np.concatenate([Xf, X_st], 1)
    p, sd_t, _ = lgb_fit_ens(X[tr_t], tgt_trend[tr_t], X[te_t], SEEDS)
    yp = np.exp(np.clip(p, -4, 4)) * ref_trend[te_t]; yt = y[te_t]
    rt = {"R2": r2(yt, yp), "RMSE": float(np.sqrt(((yt - yp) ** 2).mean())),
          "MedAPE": float(np.median(np.abs(yp - yt) / yt * 100)), "pred_seed_std": sd_t}
    p2, sd_s, _ = lgb_fit_ens(X[trS], tgt_s[trS], X[teS], SEEDS)
    yp2 = np.exp(np.clip(p2, -4, 4)) * 1000.0; yt2 = y[teS]
    rs = {"R2": r2(yt2, yp2), "RMSE": float(np.sqrt(((yt2 - yp2) ** 2).mean())),
          "MedAPE": float(np.median(np.abs(yp2 - yt2) / yt2 * 100)), "pred_seed_std": sd_s}
    res[str(ld)] = {"split_t": rt, "split_s": rs, "n_feat": int(X.shape[1]), "prefix_weeks": int(Lt)}
    print(f"  lead={ld:>2}w Lt={Lt:>2} T:R2={rt['R2']:+.4f} ({rt['MedAPE']:.1f}%) | "
          f"S:R2={rs['R2']:+.4f} ({rs['MedAPE']:.1f}%) [{time.time()-t0:.0f}s]", flush=True)
    np.savez(os.path.join(CKPT, f"m4px_gbdt2_{CROP}_{A.group}_H{H}_lead{ld}{'_'+A.tag if A.tag else ''}.npz"),
             pred_t=yp, y_t=yt, idx_t=idx_te_t, pred_s=yp2, y_s=yt2, idx_s=idx_te_s)
    del Xf, X

suffix = f"_{A.tag}" if A.tag else ""
jp = os.path.join(OUT, f"m4px_gbdt2_{CROP}_{A.group}_H{H}{suffix}.json")
json.dump({"crop": CROP, "group": A.group, "H": H, "W": W, "AGRI": AGRI, "leads": LEADS,
           "rounds": A.rounds, "seeds": SEEDS, "model": "LightGBM(4.7.0, 600轮, 多seed bagging集成)",
           "tag": A.tag, "curve": res},
          open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"[saved] {jp}  ({time.time()-t0:.0f}s)", flush=True)
