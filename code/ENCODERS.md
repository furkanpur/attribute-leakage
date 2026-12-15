# Encoder provenance

All five encoders are frozen. Every embedding matrix has one row per corpus image (18,493 rows, in manifest order),
each row L2-normalised and stored as float32. Extraction ran on an NVIDIA GeForce RTX 4090 in Docker containers
without network access; the embeddings themselves are biometric data and are not distributed.

| Encoder | d | Checkpoint | Weights SHA-256 | Embedding SHA-256 |
|---|---:|---|---|---|
| ViT-Base | 768 | `gazi_base_extended` (`model.safetensors`) | `9835b834bbfdaf92aea69f26f77eea68cd49bf3afce6cc6337171c60731c7443` | `c394b0a20727c31549a0f3dd08e2f88fa505ae68e376671d8fc530748afdaf30` |
| ViT-Large | 1024 | `gazi_large_extended` (`model.safetensors`) | `48669b37edafcfae7f247fb7efd80b96f2eb08657f972b215902d3c0f499be75` | `4fee07f9a30e6e424f6bf7b19ca5162125095d54f3bb7f06e9b3859e2117f774` |
| finger-vit | 1536 | `finger-vit_giant` (`model.safetensors`; `config.json` `5eeefae6…`) | `d386f7acae9289c075ccf3560976a3e2519da13d82cecb6aa72a0d490d208fc2` | `1929e8f430d9c69025288124ee35d30a4d2f2b229ddc49b73867cd640692eb46` |
| DeepPrint | 512 | flx `best_model.pyt` (TexMinu); real-image chain, foreground crop, ridge width 3.8 | `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28` | `ee9c92a09da85c197c688e9b7e417ff8d3226be9698dd99219d767f5865416f1` |
| DeepPrint, first extraction (ablation only) | 512 | the same weights; flx's SFinGe chain | `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28` | `4391aa90ce31d7b0fba122afa8aa5ab912a031d7c1438f4ec3839d2854d691d0` |
| ctrl-vit | 768 | DINOv2 ViT-B/14 + ArcFace fine-tune (`model.safetensors`; `config.json` `07d62c4d…`) | `a4df7eb427901788e23ad0e3223ecabcac5ad39e83d08198f652c2cd6d3b8cc5` | `18072d59e9e2a5d82f8d5eaadd0ca0b3bc3a23ce09b1d8aacb448937b1c93696` |
| dinov2b, ctrl-vit's backbone before fine-tuning (identity-training control only) | 768 | `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415` (`model.safetensors`); ctrl-vit's input chain | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` | `338ad49670c951e493e6a99b1fc0e449c4c76efceb23719920ffa972f0158ba5` (file; array `8ae96169…`) |

## Preprocessing and output

- **ViT-Base, ViT-Large** (`scripts/extract_vit.py`): PIL, convert to RGB; bilinear resize to 224 x 224; scale to
  [0, 1]; channel mean (0.761, 0.760, 0.760) and standard deviation (0.287, 0.287, 0.288); classification token of
  the last hidden state; bf16 autocast on CUDA; L2 normalisation.
- **finger-vit**: PIL, convert to RGB; torchvision `Resize((224, 224))`, `ToTensor`, the same channel statistics;
  classification token of the last hidden state (`last_hidden_state[:, 0]`); fp32; L2 normalisation.
- **DeepPrint** (used from v5 on; `scripts/extract_deepprint.py`, selected by `scripts/select_deepprint.py`): flx's
  chain for real images with two settings chosen on development images. `cv2.imread(path, IMREAD_GRAYSCALE)`;
  crop to the foreground box of `attrleak.geometry.foreground_box` (one block of margin); one white column or row
  when the height-width difference is odd; `pad_and_resize_to_deepprint_input_size(..., fill=1.0)` (white padding,
  antialiased resize to 299 x 299); `LazilyAllocatedBinarizer(3.8)`; the same network and feature as below.
  Candidates: whole image or foreground crop x ridge width 3.0 / 3.8 / 4.8; criterion: lowest EER over all pairs of
  split-0 DEF images (identity labels only). All candidates' EER, Rank-1 and TMR are in the supplement (S2).
- **DeepPrint, first extraction** (flx, https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors, commit
  `7accfca1f33b9b42bfd220e43cd5bc13b4a7fa13`): `cv2.imread(path, IMREAD_GRAYSCALE)` of the full image (no crop, no
  alignment); flx `LazilyAllocatedBinarizer(5.0)`; one zero column (taller image) or
  row (wider image) appended only when the height-width difference is odd, because flx asserts a square after
  symmetric padding; flx `pad_and_resize_to_deepprint_input_size` (zero padding to a square, antialiased resize to
  299 x 299); `DeepPrint_TexMinu(num_training_subjects=8000, num_dims=256)` with the released weights in eval mode;
  feature = concatenation of the 256-d texture and 256-d minutia embeddings (flx `extract_embeddings`,
  `EmbeddingLoader.combine`); L2 normalisation. The only local change to flx concerns loader identifiers, which do
  not enter the embedding computation.
  This is flx's chain for its synthetic SFinGe images (`flx/setup/datasets.py`, `SFINGE_BINARIZATION` followed by
  `pad_and_resize_to_deepprint_input_size`). flx's loaders for real images (`flx/data/image_loader.py`: FVC2004, MCYT,
  NIST SD4) differ: they pad with white (`fill=1.0`), centre-crop a region of interest for MCYT optical images, resize
  to 299 x 299 and only then binarise, with ridge width 1.8 (FVC), 3.8 (MCYT optical), 4.8 (MCYT capacitive, training
  set) or 4.0 (SD4).
- **ctrl-vit**: backbone `facebook/dinov2-base`, fine-tuned with an ArcFace head (s = 30, m = 0.3) on 24,588 images
  of 3,315 fingers from eight of the nine corpus sources, disjoint from the corpus by finger label and image content;
  30 epochs (batch 128, layer decay 0.75, learning rates 2e-5 backbone / 1e-3 head, seed 20261115). The kept
  checkpoint is that of the epoch with the lowest validation EER (epoch 27: 3.10% on 2,754 images of 369 validation
  fingers, 10% of the fingers of each source, disjoint from the training fingers and from the corpus; 29.0% before
  fine-tuning).
  Embedding: 224 x 224 input, ImageNet channel statistics, fp32 with TF32 disabled, L2 normalisation. Training is not
  bitwise reproducible (no deterministic-algorithm setting; augmentation seeds depend on the number of loader
  workers).

## Identity-training control (`scripts/r2_extract_dinov2.py`)

`facebook/dinov2-base`, the weights from which ctrl-vit was fine-tuned (SHA-256 checked against ctrl-vit's run record),
embedded with ctrl-vit's recipe (torchvision `Resize((224, 224))`, ImageNet mean and standard deviation, fp32 with
TF32 off, CLS token, L2). The script first re-embeds every ninth image (2,055) with ctrl-vit's weights through the
same code and checks that this reproduces the stored ctrl-vit embeddings (minimum cosine 0.9999996). Architecture,
input and preprocessing are therefore identical to ctrl-vit's; only the identity fine-tuning differs. The encoder
enters `run_grid.py` (raw and RP-256, three erasure states) and `run_mlp_grouped.py` as `dinov2b`.

## Software (extraction containers)

Python 3.12.3, PyTorch 2.9.0+cu128, torchvision 0.24.0, transformers 4.57.1, safetensors 0.6.2, OpenCV 4.11.0,
Pillow 12.0.0, NumPy 2.2.6, CUDA runtime 12.8.

## Image-format control (`scripts/extract_geo.py`)

All five encoders re-embedded from standardised inputs (`attrleak/geometry.py`; ctrl-vit and ViT-Base with
`scripts/extract_geo.py`, ViT-Large, finger-vit and DeepPrint with `scripts/extract_geo2.py`): `pad` = 8-bit grey,
padded to a square with the image's own background level; `crop` = 8-bit grey, cropped to the fingerprint
foreground, then padded. The rest of each recipe is unchanged. Re-embedding every ninth image (2,055 images) with the
original recipe reproduced the stored embeddings (minimum cosine ctrlvit 1.000000, vitb 0.999966, vitl 0.999788,
fingervit 0.999999, deepprint 1.000000).

| Embedding | Weights SHA-256 | Embedding SHA-256 |
|---|---|---|
| ctrlvit pad | `a4df7eb427901788e23ad0e3223ecabcac5ad39e83d08198f652c2cd6d3b8cc5` | `4f9017e902cb90bc3e9b4c8a816ee1baa972f2728f476440ee0578d0df2665e1` |
| ctrlvit crop | `a4df7eb427901788e23ad0e3223ecabcac5ad39e83d08198f652c2cd6d3b8cc5` | `b7992861637d6d14007bba211663fa62961477b46e5d752fade92a3e5d39a8fb` |
| vitb pad | `9835b834bbfdaf92aea69f26f77eea68cd49bf3afce6cc6337171c60731c7443` | `37cbec456fd99f43f98d825c7afd999c78a7aee316d30ab7bb58af3f17180f6d` |
| vitb crop | `9835b834bbfdaf92aea69f26f77eea68cd49bf3afce6cc6337171c60731c7443` | `43e0f6619ff138762a9f4ac19c2b387bcb3caedbc7ed6ff042c08d464397d926` |
| vitl pad | `48669b37edafcfae7f247fb7efd80b96f2eb08657f972b215902d3c0f499be75` | `90499aae256fff2ef368cdb817d4d51544a017477f51ced6d127085a05f6cd8f` |
| vitl crop | `48669b37edafcfae7f247fb7efd80b96f2eb08657f972b215902d3c0f499be75` | `8b11bb9ef3ee6ba9d902c13daea15f1a29e15cdceb4af22961a1747fe93b645d` |
| fingervit pad | `d386f7acae9289c075ccf3560976a3e2519da13d82cecb6aa72a0d490d208fc2` | `f584d81ce139bc9255e8c490d93de6461df5c93f3ded915d182cf0ce359064e3` |
| fingervit crop | `d386f7acae9289c075ccf3560976a3e2519da13d82cecb6aa72a0d490d208fc2` | `d9f18358e30a847f6481931e3e63eb6f559fc35ae7a38147f5570397af20e81b` |
| deepprint pad | `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28` | `abf01b0c5361cc03aa39cfa87ac597b75465d45df8f981632abe233d5de2bf57` |
| deepprint crop | `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28` | `6777596678544efd84854dd454d6fbb76f15933aa248d917f7e4f54e7f62f321` |

## NFIQ 2 (quality scores, from v5 on)

NFIQ 2 release 2.3.0 (commit `76b8c4e`), Ubuntu 24.04 package `nfiq2_2.3.0-1_ubuntu24_amd64.deb`
(SHA-256 `f8d3b7eec0d96d6e46416bf717ecfd3982b8aa328f700445ebf5fe48271c7c22`), binary `nfiq2`
(SHA-256 `b40aa979fa3f56f74b9e50a1afca5e3f3dbcc3f6d27104f621a918600e27df09`), in a Docker image built from
`ubuntu:24.04` and run without network access. `scripts/nfiq2_prepare.py prepare` decodes every image with Pillow,
converts it to 8-bit grey without resampling and writes a PNG declaring 500 ppi; `nfiq2 -F -j 16 -v -q -f batch -o
out.csv` scores them (no image is resampled); `scripts/nfiq2_prepare.py collect` maps the scores back to the
manifest paths (`nfiq2_v230.csv`, image-level, kept on the server) and writes the aggregate summary
(`results/nfiq2_v230/nfiq2_summary.json`). Experiments read the scores through `ATTRLEAK_NFIQ_CSV`.
