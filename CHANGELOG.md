# Changelog

All notable milestones, decision points, and choices for **ITI121 Assignment 2 (Custom Object Detection: `eyeglasses` & `wristwatch`)**.

## [v1.0.0] - 2026-12-18
### Submitted & Finalized
- Submitted **ITI121 Assignment 2** package (`ITI121_Assignment2_7408154K.pdf`, cleaned `ITI121_Assignment2_Object_Detection.ipynb`, and original/predicted test image & video) to **POLITEMall**.
- Applied final minor report polish: standardized Run 4 Test `mAP@0.5` to `0.5060` in Section 2.4 and added italicized **Figure 3** and **Figure 4** captions (`5`-page final PDF).
- Published the **Applied Deep Learning Playbook** (`2026_12_09_ITI121_A2_Playbook_PrismBrief.html`) to the Nexus Portal and added **Key Takeaways & Applied Deep Learning Lessons** to `README.md`.

## [v0.4.0] - 2026-12-08
### Added & Verified
- Completed manual bounding-box annotation in Roboflow (`165` positives + `10` Null negatives = `175` images) and generated `70/20/10` YOLOv8 split (`123` train / `35` val / `17` test) at [ITI121-eyeglasses-wristwatch](https://universe.roboflow.com/chees-workspace-ols5q/iti121-eyeglasses-wristwatch).
- Executed Baseline + 3 controlled training runs in Colab with Weights & Biases (`ITI121-Assignment2-OD`):
  - **Run 1 (`run1_baseline_yolo11n`)**: Test `mAP@0.5 = 0.4762`, `P = 0.6614`, `R = 0.4917`.
  - **Run 2 (`run2_augmented_yolo11n`)**: Heavy Mosaic/HSV/perspective augmentation; Test `mAP@0.5 = 0.3836`, `P = 0.4613`, `R = 0.5000`.
  - **Run 3 (`run3_tuned_lr_yolo11n`, Selected)**: `60` epochs, `cos_lr=True`, `patience=15`; Test `mAP@0.5 = 0.5308`, `P = 0.7418`, `R = 0.4522`.
  - **Run 4 (`run4_yolo11s_tuned`, Fixed)**: `yolo11s.pt`, `80` epochs, `AdamW`, `lr0=0.001`; Test `mAP@0.5 = 0.5060`, `P = 0.578`, `R = 0.525`.
- Exported Run 3 (`yolo11n`) to OpenVINO IR (`10.3 MB`), achieving `1.37x` CPU speedup (`250.5 ms` PyTorch vs. `182.2 ms` OpenVINO) and `~8.39 FPS` on the `1,930`-frame unseen test video (`10.6 MB` MP4).
- Deployed Run 3 OpenVINO model to Hugging Face ([ITI121-26S2/7408154K](https://huggingface.co/ITI121-26S2/7408154K)) and verified local Gradio demo (`app.py`) with clean bounding boxes and confidence scores.
- Cleaned `ITI121_Assignment2_Object_Detection.ipynb` (removed superseded Run 4 export cells and stripped exposed HF token).

### Decisions Made
- **Selected Run 3 (`yolo11n`) over Run 4 (`yolo11s`)**: Run 3 achieved the highest held-out Test `mAP@0.5` (`0.5308`), highest Precision (`0.7418`), zero false positives on unseen `test_image.jpg`, and `~2.4x` faster CPU video inference (`~8.39 FPS` vs. `~3.52 FPS`).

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
