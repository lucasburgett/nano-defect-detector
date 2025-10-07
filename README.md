# AI-Driven Metrology & Defect Detection

Lightweight PyTorch pipeline for detecting nanoscale defects in SEM/TEM images.
Runs locally to produce OK/NG classifications and pixel-level defect heatmaps on laptop CPU/GPU.

**Targets:** AUROC ≥ 0.80 (baseline), ≤ 10 ms per 512×512 tile (inference), ≤ 2 GB VRAM.

**Phases:** Data → Baselines → Lightweight Learning → Evaluation → Web Viewer → Packaging

**Tech Stack:** Python 3.10+, PyTorch, OpenCV, Albumentations, FastAPI, Gradio, ONNX Runtime.
