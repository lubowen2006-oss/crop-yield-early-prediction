# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
P0-1 样本级配对 Bootstrap：M4(NN) vs GBDT 在同一测试集、同一 lead、同一划分下的 R2 差异显著性
  - NN  pred: <DATA>/ckpt/m4pxv2_pred_{crop}_{group}_{protocol}_H{H}_pb_L{lead}.npz  (pred/pred_seed/y/idx)
  - GBDT pred: <DATA>/ckpt/m4px_gbdt2_{crop}_{group}_H{H}_lead{lead}.npz           (pred_s|pred_t / idx_s|idx_t / y_s|y_t)
  - 配对：同一个重抽样索引同时用于两模型 -> ΔR2 = R2_M4 - R2_GBDT 的 bootstrap 分布
  - B=2000，95% percentile CI，双尾 p 值
产出: output/p0_bootstrap_paired.csv
      output/P0_样本级配对Bootstrap报告_20261106.md
"""
import os, json, csv
import numpy as np

TEMP = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(TEMP, "..", "output"))
os.makedirs(OUT, exist_ok=True)

B = 2000
RNG_SEED = 20261106
CONFIGS = [
    ("brazil_corn", "first", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_corn"), 21, "巴西玉米一季"),
    ("brazil_corn", "second", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_corn"), 35, "巴西玉米二季"),
    ("brazil_soybean", "all", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_soybean"), 15, "巴西大豆"),
    ("argentina_corn", "all", os.path.join(DATA_ROOT, "processed", "m3wf2_argentina_corn"), 22, "阿根廷玉米"),
]
PROTOS = ("split_s", "split_t")
LEADS = (16, 0)


def r2(y, p):
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rows = []
missing = []
for crop, grp, data, H, cn in CONFIGS:
    ck = os.path.join(data, "ckpt")
    for proto in PROTOS:
        for ld in LEADS:
            fn = os.path.join(ck, f"m4pxv2_pred_{crop}_{grp}_{proto}_H{H}_pb_L{ld}.npz")
            fg = os.path.join(ck, f"m4px_gbdt2_{crop}_{grp}_H{H}_lead{ld}.npz")
            if not (os.path.exists(fn) and os.path.exists(fg)):
                missing.append((crop, grp, proto, ld, os.path.exists(fn), os.path.exists(fg)))
                continue
            dn = np.load(fn)
            dg = np.load(fg)
            key = "pred_s" if proto == "split_s" else "pred_t"
            kidx = "idx_s" if proto == "split_s" else "idx_t"
            ky = "y_s" if proto == "split_s" else "y_t"
            p_n, y_n, i_n = dn["pred"].astype(np.float64), dn["y"].astype(np.float64), dn["idx"]
            p_g, y_g, i_g = dg[key].astype(np.float64), dg[ky].astype(np.float64), dg[kidx]
            # 按 idx 对齐（正常情况下两者索引集合与顺序完全一致）
            if i_n.shape != i_g.shape or not np.array_equal(i_n, i_g):
                common = np.intersect1d(i_n, i_g)
                p_n = p_n[np.searchsorted(i_n, common)]
                y_n = y_n[np.searchsorted(i_n, common)]
                p_g = p_g[np.searchsorted(i_g, common)]
                y_g = y_g[np.searchsorted(i_g, common)]
                align_note = f"索引不完全一致，取交集 n={len(common)}"
            else:
                align_note = "索引完全一致"
            n = len(p_n)
            dy = np.abs(y_n - y_g).max()
            r_m, r_g = r2(y_n, p_n), r2(y_g, p_g)
            rng = np.random.RandomState(RNG_SEED + ld * 7 + (0 if proto == "split_s" else 1))
            dR = np.empty(B); RM = np.empty(B); RG = np.empty(B)
            for b in range(B):
                ii = rng.randint(0, n, n)
                yy = y_n[ii]
                rm = 1.0 - ((yy - p_n[ii]) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
                rg = 1.0 - ((yy - p_g[ii]) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
                RM[b] = rm; RG[b] = rg; dR[b] = rm - rg
            lo, hi = np.percentile(dR, [2.5, 97.5])
            p_two = 2 * min(((dR <= 0).sum() + 1) / (B + 1), ((dR >= 0).sum() + 1) / (B + 1))
            p_two = float(min(max(p_two, 2.0 / (B + 1)), 1.0))
            rows.append({
                "crop": crop, "crop_cn": cn, "group": grp, "protocol": proto, "lead": ld, "n_test": n,
                "R2_M4": r_m, "R2_GBDT": r_g, "dR2": r_m - r_g,
                "dR2_CI_lo": float(lo), "dR2_CI_hi": float(hi),
                "R2_M4_CI_lo": float(np.percentile(RM, 2.5)), "R2_M4_CI_hi": float(np.percentile(RM, 97.5)),
                "R2_GBDT_CI_lo": float(np.percentile(RG, 2.5)), "R2_GBDT_CI_hi": float(np.percentile(RG, 97.5)),
                "p_value": p_two, "sig": bool(lo > 0 or hi < 0), "align": align_note,
                "max_abs_dy": float(dy),
            })
            print(f"[{crop}|{grp}|{proto}|lead{ld:>2}] n={n} R2_M4={r_m:+.4f} R2_GBDT={r_g:+.4f} "
                  f"dR2={r_m-r_g:+.4f} CI[{lo:+.4f},{hi:+.4f}] p={p_two:.4g} {align_note}", flush=True)

# ---- Benjamini-Hochberg FDR 校正（全表 16 次检验统一校正）----
_ps = np.array([r["p_value"] for r in rows])
_order = np.argsort(_ps); _m = len(_ps); _q = np.empty(_m); _prev = 1.0
for _rank in range(_m - 1, -1, -1):
    _i = _order[_rank]
    _val = min(_prev, _ps[_i] * _m / (_rank + 1))
    _q[_i] = _val; _prev = _val
for _i, r in enumerate(rows):
    r["q_value_BH"] = float(_q[_i])
    r["sig_BH"] = bool(_q[_i] < 0.05)

csv_p = os.path.join(OUT, "p0_bootstrap_paired.csv")
with open(csv_p, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[saved] {csv_p}")

json.dump(rows, open(os.path.join(OUT, "p0_bootstrap_paired.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False, default=float)

# ---------------- 报告 ----------------
L = []
L.append("# P0 样本级配对 Bootstrap：M4 与 GBDT 的 R2 差异显著性检验\n")
L.append(f"- 日期：2026-11-06　Bootstrap 重抽样次数 B = {B}，随机种子 {RNG_SEED}")
L.append("- 口径：agri-year 统一作物年（W=13，AGRI=W+H）；lead 对应前缀长度 AGRI-lead；"
         "每个 lead 独立模型；NN 为 seed 43/44/45 集成，GBDT 为同 3 seed bagging 集成")
L.append("- 配对方式：同一个 bootstrap 重抽样索引同时作用于两模型的逐样本预测，"
         "ΔR2 = R2_M4 − R2_GBDT；区间为 2.5%–97.5% percentile CI，p 值为双尾经验 p\n")
n_s = [r for r in rows if r["protocol"] == "split_s"]
n_t = [r for r in rows if r["protocol"] == "split_t"]
def _cnt(lst, f): return sum(1 for r in lst if f(r))
L.append("## 核心结论\n")
L.append(f"- **Split-S（区域留出）**：{len(n_s)} 个检验中 M4 全部优于 GBDT 且 BH-FDR q<0.05 的有 "
         f"{_cnt(n_s, lambda r: r['dR2'] > 0 and r['sig_BH'])} 个；"
         f"ΔR2 范围 {min(r['dR2'] for r in n_s):+.4f} ~ {max(r['dR2'] for r in n_s):+.4f}")
L.append(f"- **Split-T（时间留出）**：{len(n_t)} 个检验中显著为正 {_cnt(n_t, lambda r: r['dR2'] > 0 and r['sig_BH'])} 个、"
         f"显著为负 {_cnt(n_t, lambda r: r['dR2'] < 0 and r['sig_BH'])} 个、"
         f"无显著差异 {_cnt(n_t, lambda r: not r['sig_BH'])} 个；"
         f"ΔR2 范围 {min(r['dR2'] for r in n_t):+.4f} ~ {max(r['dR2'] for r in n_t):+.4f}")
L.append("- 判定口径：CI 不跨 0 且 BH q<0.05 才计为显著；Split-T 的退化集中在时间外推难度最大的配置，"
         "写论文时须与 Split-S 分开表述，不可合并宣称「全面优于 GBDT」\n")
for proto, pcn in (("split_s", "Split-S（区域留出，未见区域）"), ("split_t", "Split-T（时间留出，未见年份）")):
    L.append(f"## {pcn}\n")
    L.append("| 作物 | 季次 | lead | n_test | R2 M4 [95% CI] | R2 GBDT [95% CI] | ΔR2 [95% CI] | p | q(BH) | 显著 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["protocol"] != proto: continue
        L.append(f"| {r['crop_cn']} | {r['group']} | {r['lead']} | {r['n_test']} | "
                 f"{r['R2_M4']:+.4f} [{r['R2_M4_CI_lo']:+.4f}, {r['R2_M4_CI_hi']:+.4f}] | "
                 f"{r['R2_GBDT']:+.4f} [{r['R2_GBDT_CI_lo']:+.4f}, {r['R2_GBDT_CI_hi']:+.4f}] | "
                 f"{r['dR2']:+.4f} [{r['dR2_CI_lo']:+.4f}, {r['dR2_CI_hi']:+.4f}] | "
                 f"{r['p_value']:.4g} | {r['q_value_BH']:.4g} | {'是' if r['sig_BH'] else '否'} |")
    L.append("")
if missing:
    L.append("## 缺失的输入\n")
    for m in missing:
        L.append(f"- {m[0]} {m[1]} {m[2]} lead{m[3]}：NN pred={m[4]}, GBDT pred={m[5]}")
    L.append("")
L.append("## 判定说明\n")
L.append("- 「显著」= ΔR2 的 95% CI 不跨 0；p 值为双尾经验 p（B 次重抽样）")
L.append("- CI 反映测试样本抽样不确定性，不包含模型随机种子方差（后者见 lead 曲线 R2_seed_std）")
L.append("- 全表样本量、索引对齐情况见同目录 p0_bootstrap_paired.csv 的 n_test / align 列\n")
rp = os.path.join(OUT, "P0_样本级配对Bootstrap报告_20261106.md")
open(rp, "w", encoding="utf-8").write("\n".join(L))
print(f"[saved] {rp}")
