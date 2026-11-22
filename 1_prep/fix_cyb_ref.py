# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
# 修复 CY-Bench maize_US 的 ref/ref_trend/tgt_trend（口径严格对齐 ACYD m3_prep_multi.py）
import numpy as np, os, sys, json
D=sys.argv[1]
y=np.load(os.path.join(D,"y.npy")).astype(np.float64)
years=np.load(os.path.join(D,"years.npy")).astype(int)
reg_id=np.load(os.path.join(D,"reg_id.npy")).astype(int)
meta=json.load(open(os.path.join(D,"meta.json"),encoding="utf-8"))
TRAIN_END, VAL_END = int(meta["train_end"]), int(meta["val_end"])
N=len(y)
logy=np.log(np.maximum(y,1.0))
tr = years <= TRAIN_END
nat_log = logy[tr].mean()
reg_u, reg_id = np.unique(reg_id, return_inverse=True)
K=2.0
cnt=np.zeros(len(reg_u)); s=np.zeros(len(reg_u))
np.add.at(cnt, reg_id[tr], 1.0); np.add.at(s, reg_id[tr], logy[tr])
reg_shrunk = (s + K*nat_log)/(cnt+K)
ref = np.exp(reg_shrunk[reg_id]).astype(np.float32)
print(f"ref(level): geo={np.exp(nat_log):.1f} kg/ha, n_reg={len(reg_u)}, 无训练样本区域数={(cnt==0).sum()}")
uy=np.unique(years)
year_mean=np.array([logy[years==t].mean() for t in uy])
tr_years=uy[uy<=TRAIN_END]
nat_slope, nat_icpt = np.polyfit(tr_years.astype(float), year_mean[uy<=TRAIN_END], 1)
print(f"national trend: {nat_slope*100:.3f}%/yr (+{100*(np.exp(nat_slope*10)-1):.1f}%/10yr) 拟合年 {tr_years.min()}-{tr_years.max()}")
year_center = (tr_years.astype(float)*np.array([(years==t).sum() for t in tr_years])).sum()/tr.sum()
reg_effect = reg_shrunk - (nat_icpt + nat_slope*year_center)
ref_trend = np.exp(nat_icpt + nat_slope*years.astype(float) + reg_effect[reg_id]).astype(np.float32)
tgt_trend = np.log(np.maximum(y,1.0)/ref_trend).astype(np.float32)
tgt_t = np.log(np.maximum(y,1.0)/ref).astype(np.float32)
chk=np.exp(tgt_trend.astype(np.float64))*ref_trend
print(f"自洽性 exp(tgt_trend)*ref_trend vs y 平均相对误差 = {np.mean(np.abs(chk-y)/y):.2e}")
print(f"ref_trend kg/ha: min={ref_trend.min():.0f} mean={ref_trend.mean():.0f} max={ref_trend.max():.0f} uniq={len(np.unique(ref_trend))}")
print(f"tgt_trend: min={tgt_trend.min():.3f} mean={tgt_trend.mean():.3f} max={tgt_trend.max():.3f}")
for nm,a in (("ref",ref),("ref_trend",ref_trend),("tgt_t",tgt_t),("tgt_trend",tgt_trend)):
    np.save(os.path.join(D,f"{nm}.npy"), a)
print("已覆盖 ref.npy / ref_trend.npy / tgt_t.npy / tgt_trend.npy")
