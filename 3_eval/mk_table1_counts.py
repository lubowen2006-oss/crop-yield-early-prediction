# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""统计各配置样本量/区域数/划分 n，供 Table 1 使用"""
import numpy as np, json, os, csv, pandas as pd

root = os.path.join(DATA_ROOT, "processed")
OUTR = OUT_DIR
TEMP = os.path.dirname(os.path.abspath(__file__))

def split_s_counts(rid):
    rng = np.random.RandomState(42)
    u = np.unique(rid); perm = rng.permutation(len(u))
    n_tr = int(round(0.7 * len(u))); n_va = int(round(0.15 * len(u)))
    mtr = np.isin(rid, u[perm[:n_tr]])
    mva = np.isin(rid, u[perm[n_tr:n_tr + n_va]])
    return int(mtr.sum()), int(mva.sum()), int((~mtr & ~mva).sum())

rows = []
season_csv = os.path.join(TEMP, 'season_brazil_corn.csv')
for f in os.listdir(TEMP):
    if 'season' in f and f.endswith('.csv'):
        season_csv = os.path.join(TEMP, f)

for crop, grp in [('brazil_soybean', 'all'), ('brazil_corn', 'first'),
                  ('brazil_corn', 'second'), ('argentina_corn', 'all')]:
    d = os.path.join(root, 'm3wf2_' + crop)
    y = np.load(os.path.join(d, 'y.npy')); yr = np.load(os.path.join(d, 'years.npy')).astype(int)
    rid = np.load(os.path.join(d, 'reg_id.npy')).astype(int)
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    m = np.ones(len(y), bool)
    if grp != 'all':
        try:
            mm = pd.read_csv(season_csv)
            src = np.load(os.path.join(root, crop + '.npz'), allow_pickle=True)
            nm = np.unique(src['regions'])
            flag = pd.Series(nm).map(mm.set_index('admin_level_2')['second']).fillna(False).astype(bool).to_numpy()
            g = flag[rid]
            m = (g == (grp == 'second'))
        except Exception as e:
            print('season split err', crop, grp, e)
    s_tr, s_va, s_te = split_s_counts(rid[m])
    rows.append(dict(cfg=crop + '_' + grp, N=int(m.sum()), R=int(rid[m].max() + 1), years=f'{yr.min()}-{yr.max()}',
                     V=len(meta['vars']), tr_end=meta['train_end'], val_end=meta['val_end'],
                     T_n_tr=int((yr[m] <= meta['train_end']).sum()),
                     T_n_va=int(((yr[m] > meta['train_end']) & (yr[m] <= meta['val_end'])).sum()),
                     T_n_te=int((yr[m] > meta['val_end']).sum()),
                     S_n_tr=s_tr, S_n_va=s_va, S_n_te=s_te))

d = os.path.join(OUTR, 'm3wf2_cyb_maize_us')
y = np.load(os.path.join(d, 'y.npy')); yr = np.load(os.path.join(d, 'years.npy')).astype(int)
rid = np.load(os.path.join(d, 'reg_id.npy')).astype(int)
meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
s_tr, s_va, s_te = split_s_counts(rid)
rows.append(dict(cfg='cyb_maize_us', N=len(y), R=int(rid.max() + 1), years=f'{yr.min()}-{yr.max()}',
                 V=len(meta['vars']), tr_end=meta['train_end'], val_end=meta['val_end'],
                 T_n_tr=int((yr <= meta['train_end']).sum()),
                 T_n_va=int(((yr > meta['train_end']) & (yr <= meta['val_end'])).sum()),
                 T_n_te=int((yr > meta['val_end']).sum()),
                 S_n_tr=s_tr, S_n_va=s_va, S_n_te=s_te))

for r in rows:
    print(r)
out = os.path.join(OUTR, 'table1_split_counts.csv')
with open(out, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('saved', out)
