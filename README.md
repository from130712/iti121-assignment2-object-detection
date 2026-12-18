# ITI121 Assignment 2 — Custom Object Detection (`eyeglasses` & `wristwatch`)

Custom 2-class non-COCO object detector trained with Ultralytics YOLO11n, tracked with Weights & Biases (`wandb`), exported to **OpenVINO** for CPU inference, and served via **Gradio**. **Status:** Submitted to POLITEMall on `2026-12-18`.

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

## Key Takeaways & Applied Deep Learning Lessons

* **Data quality beats hyperparameter complexity:** Curating `60+` clean images/class, removing `40` noisy/diagram tiles, enforcing tight manual boxes, and adding `10` Null look-alike negatives drove precision more than aggressive augmentations.
* **Heavy augmentation hurts small datasets:** Run 2 (`mosaic=1.0`, `degrees=15`, `perspective=5e-4`, `hsv`) dropped Test `mAP@0.5` from `0.4762` to `0.3836` on `123` training images.
* **Cosine LR + early stopping (`Run 3`) outperformed a bigger backbone (`Run 4`):** `YOLO11n` with `cos_lr=True, patience=15` achieved the best Test `mAP@0.5` (`0.5308`) and zero false positives on unseen test media, whereas `YOLO11s` (`9.4M` params, `AdamW`) overfit validation (`0.838` Val vs. `0.5060` Test) and ran `2.4x` slower on CPU.
* **Always select models on locked held-out data + deployment latency, not validation scores alone.**

## Repository Contents

* `cherry_pick_yolo.py` — Automated quality & diversity filter (sharpness, bounding-box area `>= 1.5%`, `<= 3` boxes/image, cartoon/diagram rejection, `dHash` deduplication) for CC BY 4.0 Roboflow exports.
* `ITI121_Assignment2_Object_Detection.ipynb` — End-to-end Colab notebook (EXIF normalization, visual sanity check, Baseline + 3 controlled runs logged to W&B, OpenVINO CPU export, Hugging Face push).
* `app.py` & `requirements.txt` — Gradio inference demo adapted from `khengkok/balloon_od`.
* `CHANGELOG.md` — Milestone log of dataset curation, experiments, deployment, and submission.

## Quick Start (Local Gradio Demo)

```powershell
pip install -r requirements.txt
$env:HF_REPO_ID = "ITI121-26S2/7408154K"
python app.py
```