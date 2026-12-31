# ProCGR: Learning from Stable Structures: Proactive Contrastive Graph Reconstruction for Multi-View Outlier Detection

## Run the demo

Install NumPy, SciPy, scikit-learn and PyYAML. Run the following from the repository root.

```sh
(cd ProCGR && python ProCGR.py)
```

The demo uses Handwritten, Table 4 and seed 0. All entry points run exactly
50 epochs. The optimizer receives only features and model parameters.
It computes scores once from the final graph. The evaluation wrapper uses
the binary outlier labels once to compute ROC AUC after training.

`run_cmod` returns `(final_auc, 50, final_scores, final_graph)`. The first two
fields now describe the final epoch. Callers that explicitly pass `epochs`
must use 50. For unlabeled inference, pass `Y_outlier=None` to skip AUC
calculation and receive `None` in the first field.

## Prepare shared benchmark inputs before training

Run the following with Python 3.11+ from the repository root. The first step
writes about 1.5 GiB to a **new** directory. The second step verifies each
file against the manifest, reads the saved views and labels, and writes raw
scores, logs and one result per trial. It never regenerates an evaluation
batch. Use a different `--out` directory to evaluate the same inputs again.

```sh
python scripts/paper_batches.py prepare runs/shared --workers 3
python scripts/paper_batches.py evaluate runs/shared --workers 3
python ProCGR/ProCGR.py --dataset Caltech101-7 --batch runs/shared/inputs/Caltech101-7_258_00.mat
```

Handwritten and Caltech101-7 are the two included datasets. Each uses seeds
0–9 for each ratio. These are repeatable new draws. The historical realization
and seeds used for the manuscript are unavailable in this repository.

| Table | Attribute / mixed / class | Handwritten counts | Caltech101-7 counts |
|---|---|---|---|
| 4 | 2% / 5% / 8% | 40 / 100 / 160 | 29 / 74 / 118 |
| 5 | 5% / 5% / 5% | 100 / 100 / 100 | 73 / 74 / 74 |
| 6 | 8% / 5% / 2% | 160 / 100 / 40 | 117 / 74 / 30 |

The total is rounded to the nearest integer, with mixed and class counts
rounded to the nearest feasible even counts and the remainder allocated to
attribute outliers. If no attributes are requested, the total must be even.
The tables use 300/2,000 and 221/1,474 positives, respectively.

- Normalize each column to [0, 1] before injection. Constant columns remain zero.
- Replace all views of attribute outliers with independent uniform draws
  within the normalized feature ranges.
- Reserve disjoint cross-class pairs in random order, mixed pairs first.
  Exchange the same randomly selected floor(V/2) views in both directions.
  For mixed pairs, independently replace **all remaining views** of both
  samples. For class pairs, leave all remaining views intact.
- Verify the set of changed rows before returning binary labels. Infeasible
  pairings or unchanged selected rows raise an error.
- The separate binary helper retains its original Bernoulli density model.
  The two released benchmarks use the continuous generator.

Each MAT file contains a 1 × V cell array `X` of N × D matrices and an N × 1
binary evaluation vector `Y` (outlier = 1). Give every method exactly the
same `X`, in the same row order. Use `Y` for evaluation only. Skip injection
and repeated scaling when loading the files. The remaining fields are for
auditing only. `original_class` is the clean class, `outlier_type` uses
0/1/2/3 for normal/attribute/mixed/class, `partner` is a one-based row index
(0 if absent), and `swap_mask` marks exchanged views. Each batch also records
the nominal `ratios`, integer `counts`, `seed` and `binary` mode.
`manifest.csv` binds batches to source, generator and file SHA-256 digests.
Newly created MATLAB headers include timestamps, so compare the arrays when
checking a fresh generation against an earlier one.

The new `generate_batch` API takes ratios in manuscript order. For existing
callers, `generate_multiview_outliers_py` and `generate_outliers` preserve
their historical argument order of attribute, class, then mixed. Use named
arguments `a=.02, b=.08, c=.05` for Table 4.

## Optimization corrections

The summed contrastive loss contributes one log denominator per consistent
neighbor. The off-diagonal gradient in Eq. (12) is the softmax probability
multiplied by the number of consistent neighbors, minus the positive-pair
indicator. An empty neighborhood contributes zero loss and zero gradient.
The implementation evaluates the log softmax with a row shift so that low
probability positive pairs are retained.

Each view starts with weight 1. For a finite negative exponent `gamma` and
positive per-view loss `M_v`, Eq. (14) updates its weight independently to
`(-M_v / gamma) ** (1 / (gamma - 1))`. There is no sum-to-one constraint.
Earlier versions used uniform weights for negative gamma and omitted the
neighbor count in the gradient. The two versions can produce different
graphs and scores.

Equation (6) reconstructs sample i with column i of the learned graph G.
For a filtered feature matrix H with samples in rows, reconstruction uses
`G.T @ H`. The per-sample squared residuals sum to the reconstruction loss
in Eq. (3) for each view. This also holds for asymmetric graphs.

The scoring coefficient is `beta * V`, where `V` is the number of views.
The code uses `beta` for scoring and `alpha` for the training loss.

## Compare negative gamma values

The following commands use each injected dataset for all five values of
gamma, holding the other parameters fixed. Each row reports the final-epoch
ROC AUC with injected outliers as the positive class. The default sweep uses
seeds 0 through 9, 50 epochs, and gamma values -5, -4, -3, -2, -1.

```sh
python scripts/compare_gamma.py --batches runs/shared --dataset Handwritten > handwritten.csv
python scripts/compare_gamma.py --batches runs/shared --dataset Caltech101-7 > caltech.csv
python -m unittest discover -s tests -v
```

The sweep accepts `--ratios ATTR MIXED CLASS` in manuscript order, defaulting
to `0.02 0.05 0.08`. Without `--batches`, it generates each seed once and
reuses the resulting data for all requested parameters.

For a short run, add `--seeds 0 --gamma -4 -1`. To use a separate dataset,
supply its configuration key with `--dataset` and its file with `--mat`.
Only Handwritten and Caltech101-7 are included.

## Set the view-consistency threshold

ProCGR filters each view, recomputes directed nearest neighbors on the
filtered features, then counts how many views support each pair. A pair
qualifies if its support fraction is strictly greater than `rho`, with
`0 <= rho < 1`. At the default `rho=0.5`, two, five and six views require
two, three and four votes, respectively. An exact tie is excluded.
At zero, the set is the union of the per-view neighbor lists.

Use the `rho` entry for each dataset in `ProCGR/config.yaml`, pass
`rho=...` to `run_cmod`, or override the demo setting on the command line.
Omitting the setting keeps the original strict majority rule. The comparison
script can sweep several thresholds on the same injected samples. It records
both the threshold and the minimum number of votes in each output row.

```sh
(cd ProCGR && python ProCGR.py --rho 0.5)
python scripts/compare_gamma.py --dataset Handwritten --gamma -4 --rho 0.1 0.3 0.5 0.7 0.9 > rho.csv
```
