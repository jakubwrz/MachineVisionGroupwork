# Apple dataset archive audit

## Scope and method

Read [detection.tar.gz](<detection.tar.gz>) (1,825,397,590 bytes) and [test_data.zip](<test_data.zip>) (1,251,569,589 bytes) directly using the requested bundled Python, `tarfile`, `zipfile`, Pillow and NumPy. No whole-dataset extraction, source mutation, training, GPU use, or external downloads. All 670 training masks and 331 segmentation test masks were decoded; training image dimensions and file hashes were checked. Audit artifacts have the `audit_` prefix.

## Exact inventory and annotation formats

| Archive/subset | Images | Labels | Interpretation |
|---|---:|---:|---|
| detection: train | 670 PNG | 670 PNG masks | Single-channel uint8 instance IDs, zero background; not binary |
| detection: test | 331 PNG | none in this archive | Same official detection test as ZIP |
| test_data: detection | 331 PNG | 12,285 box annotations | COCO-like JSON + filename-to-image-ID mapping |
| test_data: segmentation | 331 PNG | 331 PNG masks | Instance IDs, not binary |
| test_data: counting | 2,875 crops: 991 JPG + 1,884 PNG | 2,875 JSON entries | Filename -> string-valued integer count |

The TAR has 1,671 regular files, all PNG; no annotation JSON/text. The ZIP has 3,871 regular files (991 JPG, 2,877 PNG, three JSON).

### Training detection

All 670 images are width 720 x height 1280. Every mask is `(1280, 720)` uint8. Pairing by basename is exact, without missing images/masks. There are **28,183 nonzero instance IDs**, 1–123 per image, mean 42.064179, median 39. Smallest annotated instance area is **one pixel**: do not silently discard small annotations.

Count unique positive IDs, **not maximum ID**. Three masks have gaps:

| Mask basename | Actual count | Maximum ID |
|---|---:|---:|
| 20150921_131453_image401.png | 93 | 94 |
| 20150921_132038_image361.png | 66 | 67 |
| 20150919_174151_image171.png | 116 | 117 |

Convert each nonzero ID to one enclosing box, including all disconnected portions of that ID. Do not threshold all instances together or replace IDs with connected-component counts. Instance IDs are image-local, not verified tracking IDs.

### Official detection test labels

The detection ground-truth JSON has keys `info`, `images`, `licenses`, `annotations`, `categories`. Image records use **`filename`, not standard COCO `file_name`**. Category is `{id: 0, name: "apple"}`. There are 331 images and 12,285 annotations, each with `image_id`, `id`, `category_id`, `bbox`, `area`, `iscrowd`, `segmentation`. Bounding boxes are floating-point `[x, y, width, height]`; example `[301, 503, 45, 42]`. Per-image annotation counts range 1–88, mean 37.114804. No invalid/out-of-bounds boxes, duplicate image/annotation IDs, or unmatched image filenames were found. Mapping JSON has 331 filename -> image-ID entries, all matching the image table; it is not filename -> count. All 12,285 COCO `segmentation` arrays are empty. The 331 segmentation masks contain exactly 12,285 IDs with no per-image count discrepancy. **Every official box exactly matches mask `(xmin, ymin, xmax-xmin, ymax-ymin)`, WITHOUT +1**; none of the 331 image box sets match +1 extents. This is a historical endpoint convention: preserve the provided official COCO boxes for official evaluation. Preparation deliberately uses enclosing half-open pixel edges (+1), keeping one-pixel training instances valid; disclose this one-pixel difference.

### Counting test labels

The authoritative JSON exactly matches all 2,875 crop filenames. Counts are strings, to be parsed as integers. Histogram: **0:39, 1:2084, 2:570, 3:148, 4:28, 5:2, 6:4**, total **3,814 apples**. Do **not** infer truth from `_count0` suffixes: these occur on images whose JSON truth is positive. Group crops by source sequence, and at minimum by source frame before `cluster_`; random crop splitting would leak related crops. `testsetN` prefixes suggest source sequences, but their mapping to `datasetN_front/back` is not proven by filenames alone.

## Scene grouping and leakage

Use regex `^(YYYYMMDD)_(HHMMSS)_image(frame)$`; the whole date+time prefix is the minimum defensible capture group.

| Capture group | Images | Instances |
|---|---:|---:|
| 20150919_174151 | 66 | 6,472 |
| 20150919_174730 | 100 | 3,119 |
| 20150921_131234 | 59 | 2,155 |
| 20150921_131346 | 88 | 2,711 |
| 20150921_131453 | 81 | 3,482 |
| 20150921_131625 | 52 | 2,982 |
| 20150921_131729 | 34 | 1,067 |
| 20150921_131833 | 84 | 2,801 |
| 20150921_132038 | 83 | 2,890 |
| 20150921_132245 | 23 | 504 |

There are only **two capture dates** (166 images on 20150919; 504 on 20150921), so a three-way fully date-disjoint train/validation/internal-test split is **impossible**. Sequence-disjoint splits prevent frames of one named capture appearing in multiple splits, but cannot certify different trees/orchards across captures. For stronger claims obtain original acquisition metadata, merge related captures, or use date-held-out testing with sequence-held-out validation within the training date and clearly state that only test is date-disjoint.

Official test filenames have seven view groups: `dataset1_back` 40, `dataset1_front` 54, `dataset2_back` 51, `dataset2_front` 51, `dataset3_back` 45, `dataset3_front` 48, `dataset4_front` 42. If future resplitting were necessary, group by `datasetN` conservatively, not front/back alone; opposite sides may view the same trees. Current recommendation: keep **all 331 official test images untouched for final evaluation**, not training, calibration, early stopping or threshold tuning.

All 331 TAR test images have identical filenames and **identical SHA256 bytes** to the ZIP detection test images: these are not 662 independent test samples. ZIP detection and segmentation image entries have matching CRCs for all 331 filenames. Training images have no duplicate SHA256 files, and no exact SHA256 overlap with official test. These checks do not rule out perceptual/temporal/scene duplicates or re-encoded duplicate images.

## Preparation implementation requested by parent

[prepare_detection.py](<apple_counter/prepare_detection.py>) reads only `root/train/images` and `root/train/masks`, preserves instance-ID semantics, uses enclosing half-open pixel-edge boxes (`max pixel + 1`), writes normalized one-class YOLO labels, and produces YAML plus detailed manifest/summary. CLI configures roots, seed, val/test fractions, sequence/date grouping and auto-hardlink/copy/symlink behavior. It refuses stale nonempty outputs and exact cross-split duplicate bytes. Source and output trees must be separate. Strict date grouping fails if fewer than three groups exist instead of quietly weakening the policy.

Default seed 42, approximate 70/15/15 grouping, chosen using **image counts only**:

- Train: 466 images / 16,658 instances: 20150919_174730; 20150921_131234, 131346, 131625, 131833, 132038.
- Validation: 104 images / 3,986 instances: 20150921_131453, 132245.
- Internal test: 100 images / 7,539 instances: 20150919_174151; 20150921_131729.

**Caveat:** group constraints create pronounced count-density shift in this internal test (mean 75.39 vs training mean 35.75). Do not search seeds using test performance; report group-wise results, or predefine grouped cross-validation instead. Internal test is distinct from official test; YAML `test` refers to internal test only.

Synthetic end-to-end verification passed in [audit_test_prepare.py](<audit_test_prepare.py>): ID holes, disconnected same-ID pixels, one-pixel/empty/invalid masks, deterministic assignments, strict minimum group count, copying and auto hardlinks, valid normalized boxes and manifests, nonempty-output refusal, and duplicate-leakage refusal. Actual dataset preparation/training is left to the parent.

## Recommended counting approach

Train a **single-class apple detector from the instance-derived boxes** and count post-NMS detections per full frame. Use sufficient input resolution for small fruit (e.g. evaluate 960/1280 on validation if resources permit), pretrained initialization, and explicit maximum detections comfortably above the observed 123 training objects. Pick confidence/NMS thresholds and all checkpoints only on validation. Report detection AP plus count MAE/RMSE/bias, exact/within-one accuracy, and per-sequence metrics; freeze decisions before internal and official test evaluation.

For isolated cluster crops, a separate count classifier/regressor is appropriate, but it is a different input domain and benchmark. Train it only on separate training counting data; the ZIP crop labels are test-only. Do not apply a full-frame detector to tiny crops and present that as an equivalent validated counting task without separate evaluation.

These are **visible per-frame** counts, not orchard yield or unique-fruit counts across a video. Summing frame counts repeats fruit; unique counting needs tracking/deduplication and possibly front/back reconciliation. Occlusion, small labels, annotation quality and cross-capture overlap remain caveats. No exhaustive human visual validation or perceptual duplicate analysis was performed.

## Machine-readable evidence

- [Archive overview](<audit_archive_overview.json>) and complete [TAR inventory](<audit_detection_tar_gz_inventory.json>) / [ZIP inventory](<audit_test_data_zip_inventory.json>).
- [Deep report](<audit_deep_report.json>) and [per-training-mask statistics](<audit_masks.json>).
- [Official-test schema audit](<audit_test_labels_report.json>).
