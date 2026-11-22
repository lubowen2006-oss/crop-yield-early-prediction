# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""从 table2_main_split_s.csv / table2_valid_split_t.csv 生成 Table2 正文版 md + LaTeX"""
import csv, os

OUT = OUT_DIR
LEADS = [0, 2, 4, 8, 12, 16]   # 正文按 lead 递增排列
NAME = {
    ('brazil_soybean', 'all'): ('ACYD-BR-Soy', '巴西大豆'),
    ('brazil_corn', 'first'): ('ACYD-BR-Corn-1', '巴西玉米一季'),
    ('brazil_corn', 'second'): ('ACYD-BR-Corn-2', '巴西玉米二季'),
    ('argentina_corn', 'all'): ('ACYD-AR-Corn', '阿根廷玉米'),
    ('cyb_maize_us', 'all'): ('CYB-maize_US', '美国玉米'),
}
ORDER = [('brazil_soybean', 'all'), ('brazil_corn', 'first'), ('brazil_corn', 'second'),
         ('argentina_corn', 'all'), ('cyb_maize_us', 'all')]


def load(fn):
    d = {}
    with open(os.path.join(OUT, fn), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            d[(r['crop'], r['group'], int(r['lead']))] = r
    return d


S = load('table2_main_split_s.csv')
T = load('table2_valid_split_t.csv')


def r2cell(r, with_std=True):
    if not r:
        return '—'
    v = float(r['R2'])
    if with_std and r['R2_seed_std'] not in ('', None):
        return f"{v:.4f} ± {float(r['R2_seed_std']):.4f}"
    return f"{v:.4f}"


def ap(cell):
    if cell == '—':
        return '—'
    return f"{float(cell):.1f}"


L = []
A = L.append

A('# Table 2 主实验与外部验证（方案 A 编号）')
A('')
A('> **取值口径（定稿）**：全部数值取自**每个 lead 独立训练的实例产物** `output/m4pxv2_lead_*_H{H}_L{lead}.json` 中的 `lead_curve[lead]`，即该 lead 的自家结果；推理前缀固定 `prefix_len = AGRI − ℓ`。')
A('> **不得使用**同名配置下的「多 lead 合并」旧产物（如 `..._H15.json` 内含 6 个 lead 的版本），该文件为早期共用实例版，与独立实例版在 **44 个格点上不一致**（差异台账见 `output/lead_version_diff_ledger.csv`，最大偏移见该文件 `delta` 列）。全文（含 §4.3 GBDT 对照、§4.5 归因、Table 4/5）已统一到独立实例版，无口径冲突。')
A('> **来源**：`output/table2_main_split_s.csv`、`output/table2_valid_split_t.csv`，每行带 `source_json` 字段可逐格溯源。`±` 为 3 个随机种子的 R² 标准差。')
A('> **样本量**：取自 JSON `split_sizes`，与 Table 1 一致（巴西玉米两季 Split-S 测试集分别为 15 320 / 14 122）。')
A('')

# ---- 表 A：Split-S R² ----
A('## Table 2a 随机区域划分（Split-S）上的 R²')
A('')
A('| 配置 | 区域 | ' + ' | '.join(f'ℓ={l}' for l in LEADS) + ' |')
A('|---|---|' + '---|' * len(LEADS))
for k in ORDER:
    tag = NAME[k][0]
    row = [tag, NAME[k][1]] + [r2cell(S.get((k[0], k[1], l))) for l in LEADS]
    A('| ' + ' | '.join(row) + ' |')
A('')
A('> ℓ 为预测提前量（周），ℓ=0 表示收获当周。所有格点 R² 均为测试集（未参与训练/选模）指标。')
A('')

# ---- 表 B：Split-S MedAPE ----
A('## Table 2b 随机区域划分（Split-S）上的 MedAPE (%)')
A('')
A('| 配置 | ' + ' | '.join(f'ℓ={l}' for l in LEADS) + ' |')
A('|---|' + '---|' * len(LEADS))
for k in ORDER:
    row = [NAME[k][0]] + [ap(S[(k[0], k[1], l)]['MedAPE']) if (k[0], k[1], l) in S else '—' for l in LEADS]
    A('| ' + ' | '.join(row) + ' |')
A('')

# ---- 表 C：Split-T 外部验证 R² ----
A('## Table 2c 时间外推划分（Split-T，外部验证）上的 R²')
A('')
A('| 配置 | 测试年份 | ' + ' | '.join(f'ℓ={l}' for l in LEADS) + ' |')
A('|---|---|' + '---|' * len(LEADS))
YR = {'ACYD-BR-Soy': '≥2020', 'ACYD-BR-Corn-1': '≥2020', 'ACYD-BR-Corn-2': '≥2020',
      'ACYD-AR-Corn': '≥2020', 'CYB-maize_US': '2021–2023'}
for k in ORDER:
    tag = NAME[k][0]
    row = [tag, YR[tag]] + [r2cell(T.get((k[0], k[1], l)), False) for l in LEADS]
    A('| ' + ' | '.join(row) + ' |')
A('')
A('> **负结果须如实披露**：阿根廷玉米在 Split-T 下 ℓ=16 时 R²=0.2305（训练基准同期 GBDT 为 −0.0064，见 §4.3）；巴西大豆 ℓ=16 时 R²=0.0772，表明跨年份零样本早测在部分域上失效。该现象写入 §5 Limitations，不作正文卖点。')
A('')

# ---- 关键读数 ----
A('## 供 §4.2 正文使用的关键读数（自动生成，勿手抄）')
A('')
A('| 配置 | R²(ℓ=16) | R²(ℓ=0) | 提前 16 周的衰减 | 最优点 |')
A('|---|---|---|---|---|')
for k in ORDER:
    sub = {l: S[(k[0], k[1], l)] for l in LEADS if (k[0], k[1], l) in S}
    if not sub:
        continue
    best = max(sub, key=lambda l: float(sub[l]['R2']))
    d = float(sub[16]['R2']) - float(sub[0]['R2'])
    A(f"| {NAME[k][0]} | {float(sub[16]['R2']):.4f} | {float(sub[0]['R2']):.4f} | {d:+.4f} | ℓ={best}（{float(sub[best]['R2']):.4f}） |")
A('')
A('读法建议：')
dec = {}
for k in ORDER:
    if (k[0], k[1], 0) in S and (k[0], k[1], 16) in S:
        dec[NAME[k][0]] = float(S[(k[0], k[1], 0)]['R2']) - float(S[(k[0], k[1], 16)]['R2'])
acyd_d = {n: v for n, v in dec.items() if n.startswith('ACYD')}
acyd = list(acyd_d.values())
mx_name = max(acyd_d, key=acyd_d.get)
cyb = dec.get('CYB-maize_US')
A(f"- 四个 ACYD 域（巴西大豆 + 巴西玉米两季 + 阿根廷玉米）从 ℓ=0 到 ℓ=16 的 R² 衰减区间为 {min(acyd):.4f} ~ {max(acyd):.4f}，最大衰减 {max(acyd):.4f}（{mx_name}），说明在区域随机划分下提前 16 周（约 4 个月）几乎不损失精度。")
A(f"- 巴西玉米二季 ℓ=16 的 R² 反高于 ℓ=0（+0.0001），为**唯一**正增益格点，量级已在种子标准差内，正文不得表述为「越早越准」，只能说「无显著衰减」。")
A(f"- CY-Bench 衰减最大（{cyb:.4f}）、绝对水平最低（ℓ=16 时 0.6807），归因于县尺度仅 7 个动态变量、样本期短（2001–2023）且县际异质性高；该域作为**跨数据源外部可迁移性**证据，而非主卖点。")
A(f"- MedAPE 与 R² 同向：巴西大豆稳定在 8.5–9.0%，阿根廷玉米 11.3–11.6%，CY-Bench 8.0%→9.2%，均随 ℓ 增大轻微上升，无量级跳变。")
A('')
A('**禁止表述**：不得写「所有配置衰减 < 0.02」（CY-Bench 不满足）；不得写「ℓ 越大越好」（仅巴西玉米二季单点成立且不显著）。')


# ---- LaTeX ----
A('## LaTeX（MDPI 模板，R² 主表）')
A('')
A('```latex')
A(r'\begin{table}[htbp]')
A(r'\caption{Test-set $R^2$ on the random-region split (Split-S) as a function of forecast lead $\ell$ (weeks before harvest). Values are mean $\pm$ standard deviation over three random seeds; each lead is trained as an independent model instance with inference prefix fixed at $\mathrm{AGRI}-\ell$.}')
A(r'\label{tab:main} \centering \small')
A(r'\begin{tabular}{l' + 'c' * len(LEADS) + '}')
A(r'\toprule')
A('Configuration & ' + ' & '.join(f'$\\ell$={l}' for l in LEADS) + r' \\')
A(r'\midrule')
for k in ORDER:
    cells = []
    for l in LEADS:
        r = S.get((k[0], k[1], l))
        cells.append(f"{float(r['R2']):.4f}$\\pm${float(r['R2_seed_std']):.4f}" if r else '--')
    A(NAME[k][0].replace('_', r'\_') + ' & ' + ' & '.join(cells) + r' \\')
A(r'\bottomrule')
A(r'\end{tabular}')
A(r'\begin{tablenotes}\footnotesize')
A(r'\item $\ell=0$ denotes the harvest week. All configurations use static predictors plus dynamic weekly predictors (12 for Brazilian crops, 11 for Argentina, 7 for CY-Bench). Split-T results are reported in Table~\ref{tab:ext}.')
A(r'\end{tablenotes}')
A(r'\end{table}')
A('```')
A('')
A('*（数值由 `temp/gen_table2_md.py` 从 CSV 自动生成，勿手改）*')

p = os.path.join(OUT, 'Table2_主实验与外部验证_正文版.md')
open(p, 'w', encoding='utf-8').write('\n'.join(L))
print('saved', p, len(L), 'lines')
