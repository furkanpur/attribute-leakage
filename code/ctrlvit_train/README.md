# ctrl-vit: fine-tuning script and training record

ctrl-vit, the control encoder of the article, is `facebook/dinov2-base` fine-tuned with an ArcFace head on fingerprint
fingers that are disjoint from the evaluation corpus (no image and no finger in common; other fingers of most corpus
subjects are among the training fingers, see below). This folder holds the script that trained it and the record of
that run. The weights are available from the authors on request.

## Contents

| Path | What | SHA-256 |
|---|---|---|
| `scripts/train/train_control.py` | The training script, verbatim (source repository commit `75b1a86`) | `defbd674b7dc5b82376d32de7376347ed2add5ffaa6843bd125d3122698b3ad4` (= `script_sha256` of the run record) |
| `src/ijiss_btp/train/arcface.py`, `src/ijiss_btp/train/optim.py` | ArcFace head; layer-wise learning rates, warm-up cosine schedule, epoch selection (verbatim) | see `git` |
| `scripts/data/extract_grip.py`, `src/ijiss_btp/eval/stats.py`, `src/ijiss_btp/eval/metrics.py` | Excerpts: only the functions the script imports (`sha256_file`, `software_versions`, `environment`; `make_pairs`, `eer`; `compute_eer`), copied verbatim. The full modules belong to a separate, unpublished project. | |
| `train_list.csv` | The 27,342 training and validation images: relative path in the GRIP-1.0 compilation, finger label, source, role (`train` / `val`); no image data. Exported from the run's training manifest (SHA-256 `6931d2ba…` checked) by `scripts/r2_export.py --what trainlist` | `abf5317fcb145a6145c3cf18b47e96372238958569e7e88e7f219eaf7f599265` |

The script reads a Parquet manifest with the columns `path`, `identity`, `source` and a Boolean `val`. Build it from
`train_list.csv` (the column `role` becomes `val`):

```
python -c "import pandas as pd; m = pd.read_csv('train_list.csv'); m['val'] = m.pop('role').eq('val'); m.to_parquet('train_manifest.parquet', index=False)"
```

Run, inside a CUDA container with the images and the backbone weights mounted read-only (see the module docstring):

```
PYTHONPATH=src python scripts/train/train_control.py train --manifest train_manifest.parquet \
    --image-root /data/images --weights /data/weights --out /out --workers 16
```

A full run refuses to start from an unknown commit (environment variable `CANVEC_GIT_SHA`); `--smoke` lifts this.
The run is not bitwise reproducible: no deterministic-algorithm setting, and the augmentation seeds depend on the number
of data-loading workers.

## Record of the run that produced ctrl-vit (training_summary.json, 2026-11-15)

| Item | Value |
|---|---|
| Backbone | `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, `model.safetensors` SHA-256 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| Training data | 24,588 images of 3,315 fingers; validation 2,754 images of 369 fingers; sources CASIA-Subject-Ageing, CASIA-FingerprintV5, CrossMatch, FVC2000, FVC2002, NIST SD301, NIST SD302, U.are.U (not PolyU) |
| Overlap with the evaluation corpus (`../splits/partitions.csv`) | no image path and no finger label in common. By person, counted with the subject key (the part of the finger label before the finger code) in the six sources whose keys identify persons: 704 of the 711 corpus persons have other fingers among the training or validation fingers (CASIA-FingerprintV5 492 of 499; every person of SD302, SD301, CrossMatch, U.are.U and CASIA-Subject-Ageing). In FVC the key names a database and in PolyU it is empty, so person overlap cannot be determined there. Computed by `scripts/aggregate_r2.py` (`person_overlap`) |
| Training manifest | SHA-256 `6931d2ba692c23d7509cd649c190b25304742cb461da510d88b304907a743e86`; images (combined) `7630884e3690eb862d89a05ae3ba2d665c74bc04bf4c53f65bad69876fa266c2` |
| Recipe | ArcFace scale 30, margin 0.3; embedding 768 (classification token); 30 epochs, batch 128, one warm-up epoch, cosine schedule; learning rate 2e-5 (backbone, layer decay 0.75) and 1e-3 (head); weight decay 0.05; random affine (rotation 10 degrees, scale 0.9-1.1, translation 5%, fill 255), brightness and contrast jitter 0.2; 224 x 224, ImageNet channel statistics; seed 20261115 |
| Selection | Lowest validation EER: epoch 27, 3.10%; the backbone before fine-tuning (epoch 0): 29.02% |
| Output | `best/model.safetensors` SHA-256 `a4df7eb427901788e23ad0e3223ecabcac5ad39e83d08198f652c2cd6d3b8cc5`, `best/config.json` `07d62c4d7ccd147003e27a1e73f4505199b192119670d7108728c38490852585` |
| Software | torch 2.9.0+cu128, transformers 4.57.1, CUDA 12.8, one RTX 4090; evaluation in fp32 with TF32 off |
