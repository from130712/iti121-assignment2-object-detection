# ITI121 Assignment 2 — Custom Object Detection (`eyeglasses` & `wristwatch`)

Custom 2-class non-COCO object detector trained with Ultralytics YOLO11n, tracked with Weights & Biases (`wandb`), exported to **OpenVINO** for CPU inference, and served via **Gradio**.

## Project Links

* **Dataset (Roboflow Public, CC BY 4.0):** https://universe.roboflow.com/chees-workspace-ols5q/iti121-eyeglasses-wristwatch
* **Model Repo (Hugging Face, Apache 2.0):** https://huggingface.co/ITI121-26S2/7408154K
* **Training & Export Notebook:** `ITI121_Assignment2_Object_Detection.ipynb`

## Classes (Non-COCO)

* `0`: `eyeglasses`
* `1`: `wristwatch`

## Selected Model Summary (Run 3 — `run3_tuned_lr_yolo11n`)

* **Held-out Test Set (`17` images):** `mAP@0.5 = 0.5308`, `Precision = 0.7418`, `Recall = 0.4522`
* **OpenVINO CPU Speedup:** `1.37x` (`250.5 ms` PyTorch CPU → `182.2 ms` OpenVINO CPU)
* **Unseen Test Video (`1,930` frames):** `~8.39 FPS` on CPU (`10.6 MB` MP4)

## Repository Contents

* `cherry_pick_yolo.py` — Automated quality & diversity filter (sharpness, bounding-box area `>= 1.5%`, `<= 3` boxes/image, cartoon/diagram rejection, `dHash` deduplication) for CC BY 4.0 Roboflow exports.
* `ITI121_Assignment2_Object_Detection.ipynb` — End-to-end Colab notebook (EXIF normalization, visual sanity check, Baseline + 3 controlled runs logged to W&B, OpenVINO CPU export, Hugging Face push).
* `app.py` & `requirements.txt` — Gradio inference demo adapted from `khengkok/balloon_od`.
* `CHANGELOG.md` — Milestone log of dataset curation, experiments, and deployment.

## Quick Start (Local Gradio Demo)

```powershell
pip install -r requirements.txt
$env:HF_REPO_ID = "ITI121-26S2/7408154K"
python app.py
```