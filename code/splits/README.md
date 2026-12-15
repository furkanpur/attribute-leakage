# Split manifests

`partitions.csv` lists the 18,493 corpus images in the order of the D2 manifest, one row per image, with no image data:

| Column | Meaning |
|---|---|
| `path` | relative path in the GRIP-1.0 compilation (the images are available from their original providers) |
| `finger` | finger label (`source:subject:finger`), the identity used for verification and identification |
| `source` | source corpus, the `src` attribute |
| `unit` | partition unit: all images of one subject stay in one partition (`source:s:subject`); for FVC2000, FVC2002 and PolyU, whose subject keys do not separate persons, the unit is the finger |
| `split0` to `split4` | partition of the image in split *s*: `def` (development fingers, used to fit erasers and keys), `atk` (attacker's labelled fingers), `tgt` (target fingers, never used for fitting) |

The five columns are the outputs of `scripts/r2_export.py --what splits` (`split_<s>.csv`, one per split), joined on
`path`: the five files list the same images in the same order with the same finger, source and unit. Each is
`split_groups(corpus, 1000 + s)` of `attrleak/core.py`, which splits every source separately at the level of units
(40 / 30 / 30%). Checks made when the file was written: every unit lies in one partition in each split; per split,
DEF has 7,195 to 7,642 images, ATK 5,410 to 5,620 and TGT 5,374 to 5,678.

Units are formed per source from the compilation's per-source subject number. The compilation's finger labels of
two CASIA-Subject-Ageing subjects carry CASIA-FingerprintV5 subject keys (`casia_v5:066`, `casia_v5:182`), which marks
them as the same persons as two CASIA-FingerprintV5 subjects; their fingers differ, but each of these persons has two
units, which fall into different sets in 9 of the 10 combinations of person and split (Supplementary Section S1;
computed by `person_overlap` in `scripts/aggregate_r2.py`).

SHA-256 of `partitions.csv`: `e987898b33379008c68bc99ee6860f970724c1740b072653cc60a2fc1ac383ba`.
