# Apple Counting

Apple counting with deep learning. A YOLO11n detector counts apples in full orchard photos and draws one box per apple. A YOLO11n-cls classifier counts apples (0-6) in small crops of one apple cluster; an earlier ResNet18 classifier for the same task is kept for comparison.

## Results

Measured once on the official test sets, after every setting had been frozen on validation data.

| Model | Test images | MAE | RMSE | Exact | Within 1 |
|---|---:|---:|---:|---:|---:|
| Orchard, YOLO11n | 331 | 7.42 | 9.45 | 6.3% | 13.9% |
| Patch, YOLO11n-cls (in use) | 2,875 | 0.161 | 0.431 | 85.1% | 98.8% |
| Patch, ResNet18 (earlier model) | 2,875 | 0.132 | 0.390 | 87.7% | 99.1% |

MAE and RMSE are per-image count errors. Exact is the share of images counted exactly right, and Within 1 the share that is off by at most one apple. Orchard boxes matched at IoU 0.5 give precision 0.660, recall 0.693 and F1 0.676. The numbers come from [results/20261114_030046_detection/official_test_metrics.json](results/20261114_030046_detection/official_test_metrics.json), [results/20261126_193651_yolo_cls/test_metrics.json](results/20261126_193651_yolo_cls/test_metrics.json) and [results/20261114_030139_counting/test_metrics.json](results/20261114_030139_counting/test_metrics.json).

## Try it in Google Colab

[Apple_Counting_Colab.ipynb](Apple_Counting_Colab.ipynb) downloads this repository, runs both models on the demo images and shows the saved test results. Nothing is trained; the trained weights are in `models/`.

1. Open the notebook in Colab: https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/Apple_Counting_Colab.ipynb
2. Choose Runtime → Change runtime type → T4 GPU. It also runs on a CPU, only more slowly.
3. In the first code cell, set REPO_URL to this repository.
4. Choose Runtime → Run all.

The last code cell can count apples in your own uploaded images. All cells were checked by running them locally.

## Project layout

| Path | Contents |
| --- | --- |
| `apple_counter/` | Project code: data preparation, training, evaluation and prediction |
| `models/` | Trained weights and training logs of the YOLO11n orchard detector and the YOLO11n-cls patch classifier |
| `results/<timestamp>_*` | Evaluation results, audits, figures and delivery records |
| `annotations/` | Frozen data-split policy and audit label lists |
| `eval_apples/` | Demo images with their annotated counts (demo), unit tests (tests) and the final evaluation script |
| `scripts/` | Helper scripts for auditing, packaging and verification; `yolo_cls/` holds the YOLO11n-cls experiment scripts |
| `latest_model.json` | Points to the model, dataset and frozen settings in use for each task |
| `Apple_Counting_Colab.ipynb` | Colab demo notebook |
| `run_demo.ps1` | Windows prediction script |

Not included in this repository: the raw MinneApple data (`Apple Dataset/`), the processed training datasets (`datasets/`), the ResNet18 checkpoint and the weights of the tiled-model experiment. Training and reproduction need the raw data; the demo and the notebook do not. Some frozen result files still contain the paths used before the project was reorganised; `apple_counter/legacy_paths.py` translates them to the current layout.

## Running locally

Windows, from the project root in PowerShell:

```powershell
.\run_demo.ps1 -Source eval_apples/demo/orchard -Mode orchard
.\run_demo.ps1 -Source 'path\to\image_or_folder' -Mode orchard
```

Without an NVIDIA GPU, add `-Device cpu`.

The script uses the project virtual environment if there is one, otherwise the Harness Python used for training, and falls back to the system Python last. The system Python on this computer has no machine-learning dependencies, so do not use it by mistake. On other machines, create a virtual environment and run `pip install -r requirements.txt`; the GPU build of PyTorch must be compatible with the graphics driver.

Generic command:

```bash
python -m apple_counter.predict IMAGE_OR_FOLDER --mode orchard --out predictions
```

If the [selection config for this round](results/20261115_082319_optimization/selection.json) exists, the validation-selected configuration in it is loaded by default (this round kept the baseline); otherwise the older configuration is used. Pass `--selection results/20261115_082319_optimization/s_tiled/selection.json` to try the experimental tiled model explicitly, or `--selection results/20261114_030046_detection/selection.json` to force the older version. Do not swap in different weights while reusing another model's confidence settings: the SHA256 check rejects mismatches.

Output: the predicted count for each image, detection visualisations, CSV and JSON. Full orchard photos must use orchard mode.

Patch mode (`--mode patch`, or `-Mode patch` in run_demo.ps1) still loads the earlier ResNet18 checkpoint, models/20261114_025857_counting/best.pt, which is not in this repository, so it fails here. To count apples in cluster crops with the YOLO11n-cls model, use step 4 of the Colab notebook, which runs the classifier directly. The patch model only predicts 0-6 and produces no boxes. Do not crop clusters containing a different number of apples and reuse the original count label.

## Entry points

- [counting.py](apple_counter/counting.py): ResNet18 patch-counting training, validation selection and testing.
- [scripts/yolo_cls/](scripts/yolo_cls): YOLO11n-cls dataset building, training, validation selection and testing.
- [prepare_detection.py](apple_counter/prepare_detection.py): converts instance masks to detection boxes and splits by whole capture sequence.
- [detection.py](apple_counter/detection.py): YOLO11n training, validation-based confidence selection and orchard evaluation.
- [baseline.py](apple_counter/baseline.py): HSV + morphology + distance-peak baseline, plus a constant baseline.
- [predict.py](apple_counter/predict.py): inference on images or folders, no labels needed.
- [visualize.py](apple_counter/visualize.py): generates figures from existing results.
- [RESULTS.md](results/20261114_080155_delivery_baseline/RESULTS.md): measured baseline metrics, figures and limitations.
- [prepare_tiled.py](apple_counter/prepare_tiled.py): tiled data from instance masks, with tiles kept grouped by parent image.
- [tiled.py](apple_counter/tiled.py): coordinate restoration, global NMS and de-duplication of edge fragments across tiles.
- [optimize.py](apple_counter/optimize.py): single training run, protocol locking, cross-sequence calibration and the upgrade threshold.
- [OPTIMIZATION_RESULTS.md](results/20261115_082506_delivery_optimized/OPTIMIZATION_RESULTS.md): comparison of this round's optimisation experiments and why the model was not upgraded.

## Data and splits

The original archives are left unchanged. `python scripts/prepare_archives.py` extracts them into `Apple Dataset/`; the full dataset is not duplicated in the delivery ZIP.

| Data | Images | Use |
|---|---:|---|
| counting/train | 64,595 original; 64,389 after cleaning | Patch training |
| counting/val | 3,395 original; 3,381 after cleaning | Patch checkpoint, decoding and TTA selection |
| test_data/counting | 2,875 official, unchanged; strict subset 2,590 | Final patch test (reported separately) |
| detection/train → train | 466 images, 6 capture sequences | Detector training |
| detection/train → validation | 104 images, 2 capture sequences | Detector checkpoint and threshold selection |
| detection/train → internal test | 100 images, 2 capture sequences | Extra generalisation check |
| test_data/detection | 331 images, 12,285 apples | Official orchard test |

Patches are loaded from the label table; labels are not inferred from the number of images in a folder or from `_count0` in file names. The detection data are instance-ID masks, not plain binary masks; the count is the number of unique non-zero IDs, not the largest ID. An ID produces exactly one box even if it is not connected. One-pixel instances are kept, and boxes use half-open intervals (x2 = max_x + 1). The official COCO-style boxes historically use the max - min extent, and the official evaluation keeps its original boxes. This one-pixel difference can affect IoU on very small objects but not the true count.

A pixel-hash audit of the patches found 189 test images identical to images in the original train/validation sets, and 47 groups (95 images) inside the test set where identical pixels carry conflicting labels. The cleaning rules were frozen before any learned model was tested: 206 images were removed from training (identical to original validation/test images, or with conflicting labels within training), and 14 validation images identical to test images were removed. Original labels and images were not changed. Training restarted from ImageNet initialisation instead of reusing the contaminated trial checkpoint. Results on the official 2,875 images keep the original labels; a 2,590-image strict subset is also reported, under rules fixed in advance (no overlap with the original development set, no internal label conflicts, one image per pixel hash). Images were not filtered by how well they were predicted. The audit only removes pixel-identical images; it cannot prove the scenes are independent or rule out near-duplicates. The frozen rules are in [annotations/audit_counting_split_policy.json](annotations/audit_counting_split_policy.json).

The detection split uses the fixed random seed 42. Whole capture sequences stay in one set, and adjacent frames are never split at random, but different sequences may still show the same trees or orchard. There are only two capture dates, so train, validation and test cannot all be on separate dates. The internal test set is denser and should not be treated as an identically distributed random test. The 331 orchard test images in the two archives are exact duplicates and are evaluated only once. The data audit and grouping lists are kept in the delivery audit folder.

## Methods

Apple clusters, earlier model (ResNet18). ImageNet initialisation, 7 count classes (0-6), RGB input at 96×96. Loss: cross-entropy + 0.15 × SmoothL1 between the posterior expected count and the true count. AdamW, initial learning rate 5e-4, 15 epochs, batch 256, cosine schedule. Training augmentation: horizontal and vertical flips, 90° rotations and slight brightness changes; apples are never randomly cropped. The checkpoint with the lowest validation MAE is kept. Mode, median or rounded-mean decoding and horizontal-flip TTA are then chosen on the validation set only; the test set plays no part in selection. The output is a count class for the patch; the model does not claim to detect any number of apples or to locate each one.

Apple clusters, model in use (YOLO11n-cls). ImageNet-pretrained yolo11n-cls (1.53M parameters), trained on the same cleaned data with every crop resized to 96×96 without cropping. 15 epochs, batch 256, AdamW, initial learning rate 5e-4, cosine schedule. Augmentation is limited to horizontal and vertical flips and ±20% brightness; random cropping, RandAugment and random erasing are off, because they can cut off or erase apples and invalidate the count label. Unlike ResNet18 it has no 90° rotation augmentation and no expected-count SmoothL1 loss, and its checkpoint is selected by validation top-1 accuracy. Rounded-mean decoding with horizontal-flip TTA was then chosen on the validation set (validation MAE 0.0497; ResNet18 0.0393). It replaced ResNet18 so that both tasks use the YOLO11 family and because it is faster (about 571 against 130 images per second, measured in different ways), at the cost of a slightly higher test MAE (0.161 against 0.132).

Orchards (YOLO11n). COCO-pretrained initialisation, a single class "apple", boxes generated from the instance masks. Input size 960, batch 8, up to 40 epochs, AdamW, moderate geometric and colour augmentation, mosaic turned off for the last 8 epochs. Ultralytics keeps the best checkpoint by validation detection fitness. The confidence threshold is then chosen by validation count MAE alone, and two inference sizes, 960 and 1280, are compared (training is fixed at 960). NMS IoU is fixed at 0.6 and max_det at 500. The count is the number of boxes kept after NMS. Removing overlapping boxes within one image is not de-duplication across photos: counts from several photos with overlapping views cannot simply be added up to give the number of unique apples in an orchard.

Classical image-processing baseline. HSV red/yellow thresholding → 3×3 opening → small-region removal → counting local maxima of the distance transform. Colour ranges, area and peak spacing are grid-searched on the validation set only. Green apples against green leaves, occlusion and lighting cause a lot of ambiguity. The baseline is kept to show what the learned models improve on, not presented as an equally accurate method.

## Reproducing the experiments

Run from the project root, with the original data archives in that folder.

```bash
python scripts/prepare_archives.py
python -m apple_counter.prepare_detection --root "Apple Dataset/detection" --out datasets/20261113_213340_yolo
python -m apple_counter.audit_counting --data "Apple Dataset" --out results/audit_reproduced
python -m apple_counter.counting train --epochs 15 --size 96 --batch 256 --workers 4
python -m apple_counter.detection train --epochs 40 --size 960 --batch 8 --workers 4
python -m apple_counter.detection select --size 960
python -m apple_counter.baseline
python eval_apples/evaluate_final.py
python -m apple_counter.baseline --evaluate-test
python -m apple_counter.visualize
python -m unittest discover -s eval_apples/tests -v
```

The audit_counting step is optional: it rebuilds the audit, and final training uses the frozen audit_counting_split_policy.json by default. evaluate_final.py runs the final evaluation of both models; run it only after the 960 and 1280 inference sizes have been compared on the validation set and the winner frozen.

When reproducing, point training's `--out` or `--name` at a new folder to protect the delivered models. Data preparation does not overwrite a non-empty target; datasets/20261113_213340_yolo already exists and does not need to be prepared again. On out-of-memory errors, reduce the batch size; on CPU, pass `--device cpu` explicitly (patch training picks the device automatically). Different hardware or non-deterministic operations can change floating-point results; recording the seed does not guarantee bit-for-bit reproducibility.

Tiling experiment. Prepare the baseline data and code in a new working folder first; do not force-overwrite the new models or the protocol lock in the delivery folder. Tiles are cut from the original train/validation parent images; internal and official test images are never read. Training ran for at most 50 epochs with patience 10; this run stopped early at epoch 17, with the best epoch at 7. The 1,398 training views per epoch are not 1,398 independent images, and the comparison with the old model is not compute-matched.

```bash
python -m apple_counter.prepare_tiled --prepared datasets/20261113_213340_yolo --out datasets/20261115_002108_yolo_tiled
python -m apple_counter.optimize train
python -m apple_counter.optimize validate
python -m apple_counter.optimize evaluate
```

Run `optimize evaluate`, the comparison on the reused test set, only after validation selection has been frozen.

The [experiment protocol](results/20261115_082319_optimization/protocol_before_training.json) and the parent-image and tile lists were hash-locked before training, and the four candidates and five thresholds were fixed. If per-sequence cross-calibration or the upgrade threshold is not passed, the old model is kept. The test set in this round had been seen before, so this cannot be presented as a new blind test, and observing only two validation sequences cannot prove there is no overfitting.

## Metrics and limitations

Per-image MAE, RMSE, bias, exact accuracy, share of errors ≤ 1, and total-count error; a similar total on its own does not show per-image accuracy. Detection also reports precision, recall and F1 from confidence-ordered one-to-one matching at IoU ≥ 0.5; this is not COCO mAP. The mAP in the Ultralytics training log is measured on the internal validation set. Results are reported separately for validation, internal test and official test, and must not be mixed up.

The models may fail on new orchards and on very dense, blurry, harshly lit or dark, heavily occluded or out-of-distribution images. Results are measured against the dataset's annotated targets. This is not a full manual count of every background apple, pile of fallen fruit and occluded apple in the frame, and the annotated visible instances do not include apples completely hidden by leaves. Cross-frame tracking and whole-orchard yield estimation are not implemented. Training and evaluation were actually run locally; the Colab entry point is portable but has not been tested in the cloud.

## Sources and licences

- Häni, N., Roy, P. and Isler, V. (2019), MinneApple: A Benchmark Dataset for Apple Detection and Segmentation. [Data DOI](https://doi.org/10.13020/8ecp-3r13).
- [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), with ImageNet-pretrained weights.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/). The library and weights are covered by its [AGPL-3.0 / Enterprise licence](https://www.ultralytics.com/license); do not assume that generating this project removes the upstream licence obligations.
