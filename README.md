# Non-identity attribute leakage in cancelable fingerprint templates

Evaluation code and aggregate results for the article

S. F. Pur and S. Sagiroglu, "Non-identity attribute leakage in cancelable fingerprint templates from vision
transformers and the limits of linear concept erasure", submitted to the International Journal of Information
Security Science.

The study asks what a stolen index of fingerprint embeddings reveals beyond identity. Two attackers infer the
acquisition source, device code, impression type and NFIQ 2 quality tier of 18,493 images from nine sources,
using the embeddings of five frozen encoders under raw, randomly projected, BioHashed and whitened templates, before
and after linear concept erasure (LEACE and INLP).

## Contents

| Path | Contents |
|---|---|
| `code/` | the `attrleak` package, the experiment and aggregation scripts and the unit tests; `code/README.md` describes every script and gives the commands that produced the results |
| `code/splits/partitions.csv` | split manifests: relative path, finger, source and partition unit of every image, and its set in each of the five splits (no image data) |
| `code/ctrlvit_train/` | the fine-tuning script of the control encoder ctrl-vit, the record of its run and the list of its training and validation images |
| `code/ENCODERS.md` | encoder checkpoints, preprocessing and SHA-256 digests of the weights and embedding matrices |
| `results/` | per-split aggregate records (JSON Lines) of every run, from which `code/scripts/aggregate.py` writes the tables, figures and number macros of the article |

The folders of `results/` that end in `_v5`, with `nfiq2_v230/` and `corpus_stats_v5.json`, hold the runs reported in
the article: NFIQ 2 v2.3.0 quality tiers and DeepPrint embeddings from the flx extraction chain. The remaining folders
(`grid_v4`, `inlp_v4`, `budget_v2`, `format_v2`, `rev_v1`, `rev2_v2`, `geo_v1`, `mlpg_v1`) and `corpus_stats.json` hold
the earlier runs with the previous quality labels and DeepPrint embeddings; the aggregation reads `grid_v4` to report
how the quality labels changed the results (`--grid-old`).

## Running the tests

```bash
cd code
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e . pytest
.venv/bin/python -m pytest tests -q
```

The tests use synthetic data. The experiments need the fingerprint images and the encoder weights; `code/README.md`
lists the commands.

## Data

The repository contains no fingerprint images, no embeddings and no model weights. The images are available from
their original providers under their licence terms; `code/splits/partitions.csv` gives their relative paths in the
compilation. Embeddings are biometric data: they were computed and analysed on an access-controlled server, inside
containers without network access. No embeddings left it; only aggregate results and image lists without image data
were exported. DeepPrint is used through the publicly released flx weights. The ctrl-vit weights are available from
the corresponding author on request for research use, because they were trained on licensed images.

## Citation and licence

Please cite the article when you use this code or these results; `CITATION.cff` gives the citation of this software
record. The code and the result records are released under the MIT License (`LICENSE`).
