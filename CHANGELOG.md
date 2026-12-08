# Changelog

All notable milestones, decision points, and choices for **ITI121 Assignment 2 (Custom Object Detection: `eyeglasses` & `wristwatch`)**.

## [Unreleased]
- Complete manual bounding-box annotation in Roboflow (`165` positives + `10` Null negatives) and generate `70/20/10` YOLOv8 split.
- Execute Baseline + 3 controlled training runs in Colab with W&B logging.
- Export best model to OpenVINO, push to `ITI121-26S2`, verify local Gradio demo, and finalize 5-page PDF report.

## [v0.3.0] - 2026-12-08
### Progress
- Initialized public GitHub repository (`iti121-assignment2-object-detection`) and automated Drive-to-GitHub sync via Google Apps Script (`syncDriveFolderToGitHub` polling `02_Experiments_and_Code`).
- Ran `cherry_pick_yolo.py` (`80` candidates/class), manually pruned `20` noisy tiles per class (`verify_60_eyeglasses.jpg`, `verify_60_wristwatch.jpg`) down to `60 + 60` clean public images, backed them up to `02_Public_CC_BY_4`, and logged all `40` removed tiles with rationales in `ITI121_A2_Dataset_Tracker` (`Public Curation Log` tab).
- Started uploading `175` images (`60 + 60` public + `55` own `TRAIN_*`, excluding `2` `BACKUP_*` and `1` `STRESS_TEST_*`) to Roboflow (`ITI121-eyeglasses-wristwatch`).

### Decisions Made
- **Cloud-First GitHub Sync**: Adopted Google Apps Script + GitHub Contents API over a local `.git` clone inside a Drive-synced folder to prevent `.git` index corruption while keeping Drive as the single source of truth.
- **Manual Bounding-Box Annotation**: Chose `picked_*_images_only` over `picked_*_with_labels` for Roboflow upload to practice end-to-end manual annotation and enforce uniform tight-box quality across all `165` positive images.

## [v0.2.0] - 2026-12-07
### Added
- Completed own smartphone dataset across Home and Classroom L536 (`24` eyeglasses, `27` wristwatch, `10` matched & look-alike negative frames; `55` Train + `4` held-out/backup = `59` staged items).
- Compressed `~64s` unseen test video (`9058.mp4`, `71.47 MB`) and staged alongside unseen test image (`9016.jpg`) in Drive.
- Updated `cherry_pick_yolo.py` with flat-fill cartoon/diagram rejection, `max_boxes=3` cap, and `count=80` spare buffer.
- Populated Section 1 of `ITI121_Assignment2_Report_Template` with verified counts and filtering rationale.

## [v0.1.0] - 2026-12-06
### Added
- Locked 2 non-COCO classes (`0: eyeglasses`, `1: wristwatch`) and rubric targets (`>60` images/class, hard cases, `mAP@0.5` evaluation).
- Scaffolded `ITI121_Assignment2_Object_Detection.ipynb`, `app.py`, `requirements.txt`, and `ITI121_A2_Dataset_Tracker` Google Sheet.
- Sourced CC BY 4.0 Roboflow Universe datasets (*Glasses by Product* and *Wrist Watch*) and built automated `cherry_pick_yolo.py` selector.
