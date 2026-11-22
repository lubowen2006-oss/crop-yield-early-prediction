# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""重建 Table2（Split-S 主表 / Split-T 验证表），并输出 multi-vs-single lead 版本差异台账"""
import json, os, glob, re, csv
from collections import defaultdict

OUT = OUT_DIR
files = sorted(glob.glob(os.path.join(OUT, 'm4pxv2_lead_*.json')))

single = {}   # (crop,grp,proto,lead) -> rec  来自 _L{n}.json
multi = {}    # (crop,grp,proto,lead) -> rec  来自多 lead json
meta = {}

for p in files:
    m = json.load(open(p, encoding='utf-8'))
    fn = os.path.basename(p)
    crop, grp, proto = m['crop'], m.get('group', 'all'), m['protocol']
    hs = m.get('h_shift', 0) or 0
    meta[(crop, grp, proto)] = dict(H_base=m.get('H_base', m['H']), n_vars=m['n_vars'], N=m['N'],
                                    ss=m['split_sizes'])
    if hs != 0:
        continue                      # 敏感性分析，不进正文表
    mm = re.search(r'_L(\d+)\.json$', fn)
    for lead, d in m['lead_curve'].items():
        rec = dict(crop=crop, group=grp, protocol=proto, lead=int(lead),
                   prefix_len=d.get('prefix_len'), R2=d.get('R2'), R2_std=d.get('R2_seed_std'),
                   RMSE=d.get('RMSE'), MedAPE=d.get('MedAPE'), wMAPE=d.get('wMAPE'), src=fn)
        k = (crop, grp, proto, int(lead))
        if mm and int(mm.group(1)) == int(lead):
            single.setdefault(k, []).append(rec)
        else:
            multi.setdefault(k, []).append(rec)

print('single-lead 键数:', len(single), '  multi-lead 键数:', len(multi))
dup = {k: v for k, v in single.items() if len(v) > 1}
print('单lead重复键:', len(dup))

def pick(k):
    return single[k][0] if k in single else (multi[k][0] if k in multi else None)

# 差异台账
diff_rows = []
for k in sorted(set(single) | set(multi), key=lambda x: (x[2], x[0], x[1], -x[3])):
    s, mu = pick(k), (multi[k][0] if k in multi else None)
    if s and mu and abs(s['R2'] - mu['R2']) > 1e-9:
        diff_rows.append(dict(crop=k[0], group=k[1], protocol=k[2], lead=k[3],
                              R2_singlelead=round(s['R2'], 4), R2_multilead=round(mu['R2'], 4),
                              delta=round(s['R2'] - mu['R2'], 4), src_single=s['src'], src_multi=mu['src']))
print('单/多lead 版本差异格数:', len(diff_rows))

# 网格输出
def build(proto, outname):
    confs = sorted({(k[0], k[1]) for k in set(single) | set(multi) if k[2] == proto})
    leads = [16, 12, 8, 4, 2, 0]
    rows = []
    for c, g in confs:
        for ld in leads:
            r = pick((c, g, proto, ld))
            if not r:
                continue
            rows.append(dict(crop=c, group=g, protocol=proto, lead=ld, prefix_len=r['prefix_len'],
                             R2=round(r['R2'], 4), R2_seed_std=round(r['R2_std'], 4) if r['R2_std'] is not None else '',
                             RMSE=round(r['RMSE'], 1) if r['RMSE'] is not None else '',
                             MedAPE=round(r['MedAPE'], 3) if r['MedAPE'] is not None else '',
                             wMAPE=round(r['wMAPE'], 3) if r['wMAPE'] is not None else '',
                             n_test=meta[(c, g, proto)]['ss']['test'],
                             n_train=meta[(c, g, proto)]['ss']['train'],
                             n_vars=meta[(c, g, proto)]['n_vars'],
                             source_json=r['src'], tier='single-lead' if (c, g, proto, ld) in single else 'multi-lead'))
    path = os.path.join(OUT, outname)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', outname, len(rows), 'rows')
    # 预览
    print(f'   {"config":26s} ' + ' '.join(f'{l:>7d}' for l in leads))
    for c, g in confs:
        vs = []
        for ld in leads:
            r = pick((c, g, proto, ld))
            vs.append(f"{r['R2']:.4f}" if r else '   -   ')
        print(f'   {(c+"_"+g):26s} ' + ' '.join(f'{v:>7s}' for v in vs))
    return rows

build('split_s', 'table2_main_split_s.csv')
print()
build('split_t', 'table2_valid_split_t.csv')

dp = os.path.join(OUT, 'lead_version_diff_ledger.csv')
with open(dp, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys())); w.writeheader(); w.writerows(diff_rows)
print('\nsaved lead_version_diff_ledger.csv', len(diff_rows), 'rows')

print('\n== p0_* 三表列名与行数 ==')
for nm in ['p0_ablation_threecrops.csv', 'p0_m4_vs_gbdt.csv', 'p0_bootstrap_paired.csv', 'p0_hshift_unified.csv']:
    p = os.path.join(OUT, nm)
    if not os.path.exists(p):
        print(nm, 'MISSING'); continue
    with open(p, encoding='utf-8-sig') as f:
        rd = csv.reader(f); hd = next(rd); n = sum(1 for _ in rd)
    print(nm, '| rows', n, '| cols', hd)

print('\n== 各配置元信息（用于修正 Table1）==')
for k, v in sorted(meta.items()):
    print(k, '| N', v['N'], '| vars', v['n_vars'], '| ss', v['ss'])
