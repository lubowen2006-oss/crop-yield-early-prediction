# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""Fig.3 lead 曲线（双面板 Split-S / Split-T），仅取每 lead 独立实例产物"""
import csv, os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = OUT_DIR
SRC = os.path.join(OUT, 'm4px_v3_lead_curve_seedstd.csv')

STYLE = {
    ('brazil_soybean', 'all'):    ('ACYD-BR-Soy',    '#1f77b4', 'o', '-'),
    ('brazil_corn', 'first'):     ('ACYD-BR-Corn-1', '#ff7f0e', 's', '-'),
    ('brazil_corn', 'second'):    ('ACYD-BR-Corn-2', '#2ca02c', '^', '--'),
    ('argentina_corn', 'all'):    ('ACYD-AR-Corn',   '#d62728', 'D', '-'),
    ('cyb_maize_us', 'all'):      ('CYB-maize_US',   '#9467bd', 'v', '-'),
}
LEADS = [0, 2, 4, 8, 12, 16]

data = {}   # (crop,grp,proto) -> {lead: (R2, std)}
skipped = []
with open(SRC, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        hs = int(float(r['h_shift'] or 0))
        if hs != 0:
            continue
        lead = int(r['lead'])
        fn = r['file']
        m = re.search(r'_L(\d+)\.json$', fn)
        if not (m and int(m.group(1)) == lead):
            skipped.append(fn)          # 多 lead 合并旧版，弃用
            continue
        k = (r['crop'], r['group'], r['protocol'])
        data.setdefault(k, {})[lead] = (float(r['R2']), float(r['R2_seed_std']))

print('保留配置数:', len(data), '| 弃用主机数(去重):', len(set(skipped)))

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=False)
for ax, proto, title in [(axes[0], 'split_s', '(a) Split-S (random-region hold-out)'),
                         (axes[1], 'split_t', '(b) Split-T (temporal hold-out, test >= 2020 / 2021-2023)')]:
    for k, (label, color, mk, ls) in STYLE.items():
        d = data.get((k[0], k[1], proto))
        if not d:
            print('MISSING', k, proto); continue
        xs = [l for l in LEADS if l in d]
        ys = [d[l][0] for l in xs]
        es = [d[l][1] for l in xs]
        ax.errorbar(xs, ys, yerr=es, label=label, color=color, marker=mk, ls=ls,
                    lw=1.8, ms=6, capsize=3, elinewidth=0.9, alpha=0.95)
    ax.set_xlabel('Forecast lead $\\ell$ (weeks before harvest)', fontsize=11)
    ax.set_ylabel('Test $R^2$', fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(LEADS)
    ax.invert_xaxis()                      # 左=16 周（早）→ 右=0（收获周）
    ax.grid(alpha=0.3, ls=':')
    ax.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.5)
axes[0].set_ylim(0.60, 0.90)
axes[1].set_ylim(-0.05, 0.90)
axes[0].legend(fontsize=8.5, loc='lower left', frameon=True, ncol=2)
fig.tight_layout()
for ext in ['png', 'pdf']:
    p = os.path.join(OUT, f'fig3_lead_curves_splitST.{ext}')
    fig.savefig(p, dpi=300, bbox_inches='tight')
    print('saved', p)
print('\n注：x 轴已反转，左侧为提前 16 周，右侧为收获当周；误差棒为 3 个随机种子的 R² 标准差。')
