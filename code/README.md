# Non-identity attribute leakage in raw and cancelable fingerprint embeddings

Evaluation code for the IJISS manuscript *Non-identity attribute leakage in cancelable fingerprint templates from vision transformers and the limits of linear concept erasure*. The repository contains code, aggregate results and image lists without image data. It
contains no fingerprint images and no embeddings: embeddings are biometric data and stay on the server that stores
the corpus.

## Layout

```
attrleak/core.py          corpus and labels, group-disjoint splits, keyed transforms (RP, BioHashing),
                          PCA/FI pre-conditioners (precondition.py), LEACE and INLP, probes, k-means attack,
                          EER/TAR, exact and HNSW identification
attrleak/precondition.py  PCA whitening and Fisher-isotropic whitening (from the authors' earlier code base)
attrleak/geometry.py      image-geometry standardisation for the image-format control (grey, pad or foreground crop)
scripts/extract_vit.py    ViT-Base / ViT-Large embedding extraction (GPU container)
scripts/run_grid.py       main grid: 5 encoders x 5 splits x 8 template configurations x 3 erasure states
scripts/run_inlp.py       INLP privacy-utility curve (source attribute) and LEACE reference points
scripts/run_budget.py     attacker label budget
scripts/format_baseline.py  image-format baseline (width, height, aspect ratio, colour mode, file type)
scripts/aggregate.py      tables, number macros and figures from the per-split JSON records
scripts/run_revision.py   review analyses: normalised copies, gallery and prospective fits, equal-size fits,
                          verification by impostor type, per-source support, grouped MLP validation,
                          device within impression type, neighbour overlap, clustering nulls
scripts/run_revision2.py  second review round: out-of-fold cross-entropy (convex-loss) diagnostic on named
                          populations, and the original MLP early-stopping split recorded
scripts/aggregate_revision.py  macros and the fitted-record table (tab:fitset) from the review analyses (aggregate.py --revision, --revision2)
scripts/extract_geo.py    image-format control: re-embeds the corpus with ctrl-vit and ViT-Base from standardised
                          inputs (GPU container), after checking that it reproduces the stored embeddings
scripts/aggregate_geo.py  macros, the geometry table (tab:geo) and CSVs of the image-format control (aggregate.py --geo)
scripts/run_mlp_grouped.py  MLP probe with grouped early stopping for every cell of the main grid and of the
                          image-format control; these values replace the grid's MLP values (aggregate.py --mlp-grouped)
scripts/flatten_tex.py    single-file IJISS source and upload folder (class, logo, comment-free bibliography, figures)
```

Added for the first revision (results in `../results/*_v5`):

```
scripts/nfiq2_prepare.py  NFIQ 2 v2.3.0 input (8-bit grey PNG declaring 500 ppi, no resampling) and score collection
scripts/corpus_stats.py   corpus counts and quality-tier cut points for the data table
scripts/extract_deepprint.py  DeepPrint re-extraction with flx's chain for real images, six variants (GPU container)
scripts/select_deepprint.py   variant choice: lowest identity EER on the development images of split 0
scripts/extract_geo2.py   image-geometry control for ViT-Large, finger-vit and DeepPrint; GPU timing (--mode timing)
scripts/model_sizes.py    parameter and layer counts of the five encoders from their checkpoints
scripts/run_imbalance_hyper.py  class-imbalance ablation, probes tuned on the attacker set, CPU cost (attrleak/extra_a.py)
scripts/run_extra2.py     per-class metrics, random gallery, development-only quality tertiles, device-code pairs,
                          near-duplicate screen (attrleak/extra_b.py; image-level pairs stay in <out>/private/)
scripts/aggregate_b.py    macros and supplement tables of the NFIQ 2 run, the DeepPrint selection, sizes and timing
scripts/aggregate_c2a.py  macros and supplement tables of run_imbalance_hyper.py
scripts/aggregate_c2b.py  macros, supplement tables and the confusion figure of run_extra2.py
scripts/aggregate_ablation.py  design-choice summary table (tab:ablation): paired cells, mean and largest change, status changes
scripts/check_supplement_refs.py  checks that every cited supplement item exists
remote/fetch_v5.sh        copies the aggregate records of the v5 runs into ../results (no image-level files)
ENCODERS.md               encoder checkpoints, preprocessing and SHA-256 digests
remote/run.sh             container launcher: no network, data read-only, only the output directory writable
scripts/r2_extra.py       second revision round: eraser fit size (random unit subsets, size control of the
                          balanced subset), balanced-subset INLP on the remaining splits, near-duplicate sensitivity
scripts/r2_extract_dinov2.py  identity-training control: ctrl-vit's backbone before fine-tuning, ctrl-vit's recipe
scripts/r2_export.py      release lists: split manifests and ctrl-vit's training list (no image data)
scripts/aggregate_r2.py   macros and supplement tables of the round-2 analyses (aggregate.py --r2 ../results/r2_v5)
splits/partitions.csv     split manifests: path, finger, source, unit and the set of every image in each split
ctrlvit_train/            ctrl-vit's fine-tuning script, the record of its run and its training list
tests/                    unit tests and a synthetic end-to-end test (no real data)
```

The aggregation writes the macros, table rows, figures and summary CSVs to `../manuscript/generated/` and the
per-split supplementary tables to `../manuscript/generated/supplement/`: support by source and by attribute
(targets, gallery, queries, attacker), source recall, per-source verification with pair counts and the number of
qualifying splits, label-budget support and units, cross-entropy diagnostic and the original MLP split. Balanced
accuracies and verification rates (EER, TMR, FMR) are in per cent, except in `mlp_original_split.csv`, where
`mlp_ba`, `val_rows_with_copy` and `val_rows_unit_shared` are proportions and `pair_diff` is an absolute
difference in percentage points.
In `attack_summary.csv`, `mlp_ba` is the grouped-early-stopping MLP, `mlp_ba_orig` and `mlp_f1_orig` are the
built-in-split MLP of the grid, and the spread of `best_ba` is that of the probe with the highest mean. The
`src_mlp` and `dev_mlp` fields of `inlp_summary.csv` use the built-in split (they are not reported in the paper).

## Running

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e . pytest
.venv/bin/python -m pytest tests -q

# on the data server, from this directory
remote/run.sh ~/attrleak/runs/grid 16 64g python scripts/run_grid.py --out /out --workers 14
remote/run.sh ~/attrleak/runs/inlp 10 40g python scripts/run_inlp.py --out /out --workers 10

# locally, on the copied aggregate records
remote/run.sh ~/attrleak/runs/rev_v1 25 80g python scripts/run_revision.py --workers 25    # on the server
remote/run.sh ~/attrleak/runs/rev2_v2 25 80g python scripts/run_revision2.py --workers 25  # on the server
# image-format control: GPU extraction (images, manifest, stored embeddings and checkpoints mounted read-only, no
# network; output ~/attrleak/data/d2_geo, mounted at /data/geo), then the paired grid on the four control encoders
remote/run.sh ~/attrleak/runs/geo_v1 16 64g python scripts/run_grid.py --out /out --no-single --key-disp 0 \
    --encoders ctrlvitpad,ctrlvitcrop,vitbpad,vitbcrop --configs raw,rp256 --workers 14   # on the server
remote/run.sh ~/attrleak/runs/mlpg_v1 30 96g python scripts/run_mlp_grouped.py --out /out --workers 25  # on the server
.venv/bin/python scripts/aggregate.py --grid ../results/grid_v4 --inlp ../results/inlp_v4 \
    --budget ../results/budget_v2 --format ../results/format_v2/format_baseline.json \
    --revision ../results/rev_v1 --revision2 ../results/rev2_v2 --geo ../results/geo_v1 \
    --mlp-grouped ../results/mlpg_v1 --out ../manuscript
.venv/bin/python scripts/flatten_tex.py ../manuscript/main.tex ../manuscript/submission/ijiss_main.tex
```

The revised manuscript is built from the v5 runs, which repeat every analysis with the NFIQ 2 v2.3.0 quality tiers
and the corrected DeepPrint embeddings. Each server job is one `remote/run.sh` call as above, for example:

```bash
remote/run.sh ~/attrleak/runs/grid_v5 14 40g python scripts/run_grid.py --out /out --workers 14
remote/run.sh ~/attrleak/runs/geo_v5 14 40g python scripts/run_grid.py --out /out --no-single --key-disp 0 \
    --encoders vitbpad,vitbcrop,ctrlvitpad,ctrlvitcrop,vitlpad,vitlcrop,fingervitpad,fingervitcrop,deepprintpad,deepprintcrop \
    --configs raw,rp256 --workers 14
remote/run.sh ~/attrleak/runs/c2a_v5 14 40g python scripts/run_imbalance_hyper.py --what imbalance --out /out --workers 14
remote/run.sh ~/attrleak/runs/c2a_v5 14 40g python scripts/run_imbalance_hyper.py --what hyper --out /out --workers 14
remote/run.sh ~/attrleak/runs/c2a_v5 2 8g python scripts/run_imbalance_hyper.py --what timing --splits 0 --out /out --workers 1
remote/run.sh ~/attrleak/runs/x2_v5 14 48g python scripts/run_extra2.py \
    --what randgallery,perclass,deftertiles,devpairs,dupscreen --out /out --workers 14
# run_inlp.py, run_budget.py, run_revision.py, run_revision2.py and run_mlp_grouped.py as above, into *_v5
# second revision round, into ~/attrleak/runs/r2/<analysis>; r2_extract_dinov2.py runs in the GPU
# container with the D2 manifest, the images, ctrl-vit's weights and the dinov2-base snapshot mounted read-only
remote/run.sh ~/attrleak/runs/r2/fitsize 10 40g python scripts/r2_extra.py --what fitsize --out /out --workers 10
remote/run.sh ~/attrleak/runs/r2/dupsens 8 32g python scripts/r2_extra.py --what dupsens --out /out --workers 8
remote/run.sh ~/attrleak/runs/r2/inlpbal 8 24g python scripts/r2_extra.py --what inlpbal --splits 2,3,4 --out /out --workers 8
remote/run.sh ~/attrleak/runs/r2/grid 10 32g python scripts/run_grid.py --out /out --encoders dinov2b \
    --configs raw,rp256 --no-single --key-disp 0 --workers 10
remote/run.sh ~/attrleak/runs/r2/mlpg 6 24g python scripts/run_mlp_grouped.py --encoders dinov2b --out /out --workers 5
remote/run.sh ~/attrleak/runs/r2/splits 2 8g python scripts/r2_export.py --what splits --out /out
remote/fetch_v5.sh    # locally, from this directory
.venv/bin/python scripts/aggregate.py --grid ../results/grid_v5 --inlp ../results/inlp_v5 \
    --budget ../results/budget_v5 --format ../results/format_v5/format_baseline.json \
    --revision ../results/rev_v5 --revision2 ../results/rev2_v5 --geo ../results/geo_v5 \
    --mlp-grouped ../results/mlpg_v5 --corpus-stats ../results/corpus_stats_v5.json \
    --nfiq ../results/nfiq2_v230 --dp ../results/dp_v5 --geo2 ../results/geo2_v5 --c2a ../results/c2a_v5 \
    --c2b ../results/x2_v5 --ablation --dporig ../results/dporig_v5 --grid-old ../results/grid_v4 \
    --r2 ../results/r2_v5 --out ../manuscript
```

The figures take their colours from `ENC_COLOR` in `scripts/aggregate.py` (an Okabe-Ito subset, one colour per
encoder); the confusion matrices use a white-to-ctrl-vit scale from the same palette.

Every record carries the split seed, the key seed and the data source. Keys are derived from 32-bit seeds, which
suffice for measurement but not for deployment.
