# ITI121 Assignment 2 — Custom Object Detection (`eyeglasses` & `wristwatch`)

Custom 2-class non-COCO object detector trained with Ultralytics YOLO, tracked with Weights & Biases (`wandb`), exported to **OpenVINO** for CPU inference, and served via **Gradio**.

## Project Links

* **Dataset (Roboflow Public, CC BY 4.0):** `[Insert Roboflow Project URL]`

* **Model Repo (Hugging Face, Apache 2.0):** `https://huggingface.co/ITI121-26S2/[Insert Student No.]`

* **Training & Export Notebook:** `ITI121_Assignment2_Object_Detection.ipynb`

## Classes (Non-COCO)

* `0`: `eyeglasses`

* `1`: `wristwatch`

## Repository Contents

* `cherry_pick_yolo.py` — Automated quality & diversity filter (sharpness, bounding-box area `>= 1.5%`, `<= 3` boxes/image, cartoon/diagram rejection, `dHash` deduplication) for CC BY 4.0 Roboflow exports.

* `ITI121_Assignment2_Object_Detection.ipynb` — End-to-end Colab notebook (EXIF normalization, visual sanity check, Baseline + 3 controlled runs logged to W&B, OpenVINO CPU export, Hugging Face push).

* `app.py` & `requirements.txt` — Gradio inference demo adapted from `khengkok/balloon_od`.

* `CHANGELOG.md` — Milestone log of dataset curation, experiments, and deployment.

## Quick Start (Local Gradio Demo)

```
pip install -r requirements.txt
python app.py

```