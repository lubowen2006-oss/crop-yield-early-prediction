# Early-Season Crop Yield Prediction with Multi-Source Spatiotemporal Fusion

Reference implementation of the experiment pipeline used in our manuscript
(*submitted to Agriculture*, MDPI). The repository covers the full chain:
raw ACYD tables -> weekly tensors -> trend/season preprocessing -> neural and
gradient-boosting training -> lead-time curves -> tables, figures and
explainability analyses, plus the CY-Bench external-validation branch.

Nothing here redistributes data. Only code, a small region-to-state lookup
table and documentation are versioned.

---

## 1. What this repository contains

| Folder | Contents |
|---|---|
| `config.py` | Single source of truth for all paths (env-var override, no hard-coded absolutes) |
| `m3_model.py` | `PhenoYieldNetLite`: Conv-Attention temporal encoder + static MLP, mask-aware pooling |
| `1_prep/` | ACYD ingestion, detrending / walk-forward reference construction, season flags, CY-Bench conversion |
| `2_train/` | Neural training loop, LightGBM baselines, modality ablation |
| `3_eval/` | Lead-curve aggregation, seed std, paired bootstrap, table builders |
| `4_transfer/` | CY-Bench transfer / zero-shot evaluation |
| `5_xai/` | Gradient- and permutation-based attribution, partial-dependence grids |
| `6_figures/` | Publication figures (lead curves, table plots) |
| `docs/PROTOCOL.md` | Formal definition of the A' protocol, splits and reference model |

## 2. Environment

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. The reference numbers in the paper were produced on a
single consumer GPU (8 GB); **CPU-only runs reproduce the same numbers**, they
merely take longer. LightGBM baselines are CPU-only by design.

## 3. Data

We use two public datasets. Neither is vendored in this repository.

| Dataset | Source | Licence |
|---|---|---|
| ACYD (Argentina, Brazil, Mexico; weekly admin-2 covariates 1979-2024) | Hugging Face `notadib/ACYD` | CC BY 4.0 |
| CY-Bench (external validation, US maize) | Zenodo `10.5281/zenodo.11502142` | see dataset page |

The ACYD pre-processing pipeline we follow is
`github.com/Neehan/amazing-crop-yield-datasets` (MIT).

Place the ACYD tree so that `config.DATA_ROOT` resolves (default `data/acyd`):

```
data/acyd/<country>/final/features/features_chunk_*.csv
data/acyd/<country>/final/crop/crop_<crop>_yield.csv
data/acyd/processed/                 # generated, git-ignored
```

Point elsewhere with `export CROP_YIELD_DATA_ROOT=/path/to/acyd`.

## 4. Reproducing the main result (one crop, one lead)

```bash
# 4.1 build weekly tensors [N, 52, F] + static vector  ->  processed/brazil_corn.npz
python 1_prep/pp_acyd.py brazil

# 4.2 mask / standardise / detrend targets              ->  processed/m3_brazil_corn/
python 1_prep/m3_prep_multi.py --crop brazil_corn

# 4.3 anchored walk-forward reference (Split-T only)     ->  processed/m3wf2_brazil_corn/
python 1_prep/m3_prep_wf2.py --crop brazil_corn

# 4.4 first- vs second-season (safrinha) region flags    ->  output/season_flag_brazil_corn.csv
python 1_prep/m4_season_diag.py

# 4.5 train the neural model over a lead grid (3 seeds by default)
python 2_train/m4px_train2.py \
    --data data/acyd/processed/m3wf2_brazil_corn \
    --crop brazil_corn --protocol split_s --group second \
    --leads 0,4,8,12,16 --season_csv output/season_flag_brazil_corn.csv

# 4.6 aggregate the per-lead JSONs into the reported CSV / Markdown / figure
python 3_eval/agg_m4px.py
python 3_eval/build_table2.py
python 6_figures/fig3_lead_curve.py
```

Swap `--protocol split_s` for `--protocol split_t` to run the temporal split.
Run any script with `-h` for the complete argument list; `--smoke 1` executes a
fast end-to-end sanity check.

**Baselines and ablations**

```bash
python 2_train/m4px_gbdt2.py  --data ... --crop brazil_corn --leads 0,16
python 2_train/m4px_ablate2.py --data ... --crop brazil_corn --lead 8 --drop met
python 3_eval/p0_bootstrap.py            # paired bootstrap, 2000 resamples
```

**Explainability**

```bash
python 5_xai/xai_v2.py                   # per-variable attribution, checkpoints
python 5_xai/xai_v3.py                   # lead-window and PDP grids
python 5_xai/fig_xai.py
```

**CY-Bench external validation**

```bash
python 1_prep/s0_cyb2npz.py --data-dir <cyb_root>/data/maize/US --out output/cyb_maize_us.npz
python 1_prep/cyb_to_m4px.py
python 1_prep/fix_cyb_ref.py <reference-csv>
python 4_transfer/s4_transfer.py
python 4_transfer/p0_eval.py
```

## 5. Output naming

Training writes one JSON per (crop, group, protocol, horizon, lead):

```
output/m4pxv2_lead_<crop>_<group>_<protocol>_H<H>_L<lead>.json
```

The `_L<lead>` suffix is what makes a run a *formal* instance. Diagnostic
variants (`_diag`, `_pb`) and calendar-sensitivity variants (`_hs±4`) are
written with explicit tags and must not be mixed into reported tables —
`3_eval/agg_m4px.py` filters on the exact pattern above.

## 6. Reproducibility notes

- Every reported score is a **3-seed ensemble mean** (seeds `43,44,45` unless
  overridden via `--seeds`); `±` in the paper is the standard deviation across
  those seeds, not a confidence interval.
- Differences below 0.01 in R^2 are inside the seed-noise band and are not
  interpreted as real in the manuscript.
- For Brazil soybean the horizon is shorter than the longest lead
  (`H = 15`, `lead = 16`), i.e. the available window is empty at that lead.
  The code returns the degenerate case explicitly; see `docs/PROTOCOL.md`.
- `3_eval/rebuild_seedstd.py` regenerates the seed-std column from the raw
  per-seed JSONs if you re-run training.

## 7. Licence and citation

Code released under the MIT licence (see `LICENSE`). The datasets keep their
own licences; if you use ACYD or CY-Bench, cite their original papers.

If you use this code, please cite the accompanying article (full reference will
be added upon acceptance).

## 8. Contact

Issues and pull requests are welcome. For questions about the manuscript,
please contact the corresponding author.
