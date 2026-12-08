# Changelog

All notable milestones for **ITI121 Assignment 2 (Custom Object Detection: `eyeglasses` & `wristwatch`)**.

## [Unreleased]
- Merge curated public (`60 + 60`) and own (`55`) Train images in Roboflow (`70/20/10` split).
- Execute Baseline + 3 controlled training runs in Colab with W&B logging.
- Export best model to OpenVINO, push to `ITI121-26S2`, verify local Gradio demo, and finalize 5-page PDF report.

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
