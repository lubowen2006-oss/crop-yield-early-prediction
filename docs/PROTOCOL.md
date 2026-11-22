# A' Protocol — formal definition

This note fixes the notation used throughout the code. Anything not defined
here follows the manuscript.

## 1. Agricultural-year window

For target year `Y` and region `r`, the input sequence is built over an
*agricultural year* rather than a calendar year:

```
A(Y, r) = [ Y-1 w(53-W) .. Y-1 w52 ]  ++  [ Y w1 .. Y wH ]
AGRI_LEN = W + H,      W = 13 (default, --pre_weeks)
```

`W` pre-season weeks from the previous agricultural year are prepended so that
sowing-time covariates are available, and `H` in-season weeks come from the
target year. Missing weeks are carried as NaN together with an explicit mask
channel; they are never silently zero-filled.

## 2. Lead time

Lead `k` truncates the sequence to its first `AGRI_LEN - k` weeks:

```
k = 0   ->  full window (upper bound of the achievable score)
k = 16  ->  the model sees data up to 16 weeks before the window ends
```

The input length therefore shrinks monotonically with `k`; the network is
trained with random prefix lengths so that a single checkpoint serves the whole
lead grid (`--win_min` sets the shortest admissible prefix).

## 3. Split protocols

| Protocol | Definition | Purpose |
|---|---|---|
| `split_s` | Regions partitioned 70/15/15 (permutation seeded at 42), all years retained | Spatial generalisation to unseen admin-2 units |
| `split_t` | train `year <= 2014`, val `2015-2019`, test `>= 2020` | Temporal extrapolation |
| CY-Bench | Train on ACYD, evaluate on US maize without target-domain labels | External validity |

## 4. Target transform

- `split_s`: `y' = log(y / 1000)` — scale only.
- `split_t`: `y' = log(y / ref(t, r))` — the trend is removed with an **anchored
  walk-forward reference** built only from information available before `t`:

```
slope(t)   = OLS slope of the national log-mean over the last W years (W = 20)
level(t)   = mean of the national log-mean over the last L years       (L = 5)
nat(t)     = level(t) + slope(t) * (t - centre of the L-year window)
reg_eff(r) = shrunk(r) * (regional mean - national mean over the same years)
             shrinkage k = 2
ref(t, r)  = exp( nat(t) + reg_eff(r) )
```

No future observation enters `ref`. Reversing the transform is the caller's
responsibility when converting predictions back to physical units.

## 5. Model

`m3_model.PhenoYieldNetLite`

- temporal branch: stacked dilated convolution blocks + multi-head attention
  over weeks, mask-aware pooling (pooled over valid weeks only);
- static branch: MLP `62 -> 128 -> 128` over the region's static covariates;
- fusion: concatenation -> MLP head -> scalar yield;
- NaN semantics: inputs are `value * mask` plus an explicit mask channel, so a
  missing week is distinguishable from a zero-valued week.

## 6. Degenerate case (`h = 0`)

When `H < k`, no in-season week of the target year remains inside the window
and the effective in-season horizon `h(k)` is zero: the prediction is made from
the previous agricultural year plus the pre-season block only. This happens for
Brazil soybean (`H = 15`, `k = 16`). The code emits this case explicitly with
`h = 0` in the run metadata; it must be reported, never silently read as a
"same-year-information" prediction.

## 7. Aggregation

Per lead, three seeds are trained and their predictions averaged. Reported R^2
is the ensemble value; the `±` term is the standard deviation of the three
individual seed scores. Paired comparisons against baselines use 2000 bootstrap
resamples over regions (`3_eval/p0_bootstrap.py`).
