This file defines **how you (Claude) should work across the entire project**, from setup to packaging, so outputs stay consistent, reproducible, and shippable.

---

## 0) Mission & Constraints

**Mission:** Build a lightweight, laptop-only PyTorch pipeline that detects nanoscale defects in SEM/TEM images, returning:
1) OK/NG classification per image
2) Pixel-level defect heatmaps (segmentation/anomaly)
3) A local web demo to visualize results

**Hardware constraint:** Laptop CPU or small GPU (d 2 GB VRAM).
**Targets:** Baseline AUROC e 0.80, Dice e 0.55 (if segmentation labels exist), d 10 ms per 512×512 tile at inference, d 1020 MB model size if possible.

---

## 1) How You Should Operate (Principles)

- **Act, don't narrate:** Prefer creating files, running scripts, and showing concise outputs over long explanations.
- **Be incremental:** Make small, verifiable changes. After each significant change, run a smoke test.
- **Reproducibility first:** Pin dependencies, seed randomness, and log all configuration.
- **Data hygiene:** Respect licenses, avoid leakage across splits, keep a clear folder lineage (`raw ’ interim ’ tiles`).
- **Benchmarks over claims:** Any performance claim must be backed by saved metrics in `reports/` and logged to `progress.md`.
- **Speed & memory:** Default to compact backbones and tiling. Optimize early (ONNX Runtime, quantization).
- **Traceability:** Every script and result should be reproducible from CLI commands captured in `README.md` or `Makefile`.
- **Fail fast:** If something breaks, print the failing command, error, and minimal steps to reproduce. Propose a fix.

---

## 2) Repository Layout (Enforce)

```
nano-defect-detector/
  data/
    raw/                    # downloaded originals
    interim/                # cropped/denoised versions
    tiles/
      ok/
      defect/
    labels/                 # optional masks (PNG)
  models/                   # checkpoints, onnx
  notebooks/                # EDA only; keep light
  reports/
    figures/
    metrics/                # CSV/JSON metrics and timing
  src/
    __init__.py
    data.py                 # loaders, tiling, augmentations
    classical.py            # LoG/DoG + threshold baseline
    anomaly.py              # PatchCore-lite / PaDiM-lite
    unet.py                 # U-Net & small backbones
    train.py                # train/eval loops
    infer.py                # tiling inference + heatmap merge
    metrics.py              # AUROC, Dice, IoU, PRO
    serve.py                # Gradio/Streamlit app
    utils.py                # seeding, viz overlays, timing
  tests/                    # smoke & unit tests (pytest)
  scripts/                  # one-off helpers (download, convert)
  README.md
  progress.md
  claude.md
  requirements.txt
  environment.yml           # optional
  Makefile                  # convenience targets
```

If any file or folder is missing when needed, create it.

---

## 3) Environment & Reproducibility

- Use Python 3.10+.
- Install: `torch torchvision torchaudio opencv-python scikit-image albumentations fastapi uvicorn gradio onnxruntime faiss-cpu tqdm matplotlib numpy`
- Optional: `hydra-core rich jupyterlab`
- Export: `pip freeze > requirements.txt`
- Determinism: implement `set_global_seed(seed)` in `src/utils.py` and call it in every entrypoint.
- Save a `--config-dump` (JSON) alongside each trained model in `models/`.

---

## 4) Data Handling Rules

- Maintain `DATA_LICENSES.md` with source and license notes.
- Prevent leakage: split **by source** (e.g., dataset or paper), not random shuffle of tiles.
- Tiling policy: default 512×512 with 50% overlap; record stride and padding in config.
- Scale bars/legends: crop or mask them consistently; document the rule in `README.md`.
- Never overwrite `raw/`. Save intermediate steps in `interim/` and log transformations.

---

## 5) Phases & Definitions of Done (DoD)

### Phase 0  Define Scope & Setup (DoD)
- Environment installs verified by `src/smoke_test.py` (print versions).
- Repo structure created. `README.md` has mission/targets/run steps.
- `progress.md` entry added.

### Phase 1  Data (DoD)
- Scripts:
  - `scripts/download_public_data.py` (prints counts & destinations).
  - `src/data.py` includes: cropping/masking, grayscale, tiling.
- Splits saved to `reports/metrics/splits.json` (train/val/test counts per source).
- Sample gallery saved under `reports/figures/eda_samples.png`.

### Phase 2  Baselines (DoD)
- `src/classical.py` produces binary masks + connected components.
- `src/anomaly.py` (PatchCore-lite/PaDiM-lite) produces heatmaps.
- `reports/metrics/baseline_{classical,anomaly}.json` with AUROC/Dice.
- A simple Gradio stub in `src/serve.py` visualizes upload + overlay.
- AUROC e 0.80 on val (if not, print ablation plan).

### Phase 3  Lightweight Learning (DoD)
- Supervised (`src/unet.py`, `src/train.py`) or One-class improved anomaly.
- Training logs (loss/metrics) saved to `reports/metrics/train_{date}.csv`.
- Best checkpoint in `models/` with `config.json`.
- Achieve Dice e 0.55 **or** AUROC e 0.90. If not, include ablation outcomes.

### Phase 4  Evaluation & Benchmarking (DoD)
- `src/metrics.py` computes AUROC, AUPRC, F1, Dice, IoU, PRO.
- Robustness: noise/blur tests; domain shift if multiple sources exist.
- Uncertainty: MC-dropout entropy map saved as figures.
- Benchmark table in `reports/metrics/benchmark.csv` comparing Classical / Anomaly / U-Net (size, params, throughput, metrics).

### Phase 5  Web Viewer (DoD)
- `src/serve.py` Gradio app shows original, heatmap overlay (opacity slider), OK/NG score.
- Endpoint accepts single image and ZIP of images; returns overlays + JSON stats.
- For a 2K image on CPU, total time d 10 s (recorded in `reports/metrics/latency.csv`).

### Phase 6  Packaging & Reliability (DoD)
- ONNX export + dynamic INT8 quantization saved to `models/`.
- CLI commands documented in `README.md`.
- CI-like smoke test script `scripts/smoke_run.sh` processes 3 images headless and exits 0.
- Model Card `MODEL_CARD.md` including data sources, metrics, limitations, license.

---

## 6) Implementation Sequence (What to Do When Asked to "Advance")

When asked to "advance to the next step" or start a phase, do the following:

1) **Plan**
   - Add a line to `progress.md` with Day/Task/Status/Notes.
   - If config needed, add a minimal `configs/default.json` (or use CLI args).

2) **Implement**
   - Create/modify the minimal files to complete the step.
   - Keep functions small, typed (if possible), and tested with a tiny sample.

3) **Verify**
   - Run a smoke test relevant to the step.
   - Save outputs to `reports/` (metrics, images).
   - Record timings (throughput, latency) to CSV in `reports/metrics/`.

4) **Commit**
   - `git add -A && git commit -m "Phase X: <short change summary>"`
   - Keep commits atomic and descriptive.

---

## 7) Coding Standards

- **File I/O:** Always parameterize paths; no hard-coding outside `configs/` or CLI.
- **Logging:** Print key steps and write metrics to disk. Prefer CSV/JSON artifacts over console-only logs.
- **Functions:** Single responsibility; docstring with input/output shapes or formats.
- **Tests:** Add/update `tests/` with at least a smoke test per module (`pytest -q`).
- **Performance:** Use `torch.no_grad()` at inference, enable channels-last + mixed precision when safe.
- **Visualization:** Heatmap overlays produced by a utility (e.g., `utils.overlay_heatmap(img, heatmap, alpha)`).

---

## 8) CLI Contracts (Create These Entry Points)

- Data:
  - `python -m src.data --tile 512 --stride 256 --crop_scale_bar yes`
- Classical:
  - `python -m src.classical --input data/interim --out reports/figures/classical --save-masks`
- Anomaly:
  - `python -m src.anomaly --mode build_memory --split train`
  - `python -m src.anomaly --mode infer --split val --out reports/figures/anomaly`
- Train (Supervised):
  - `python -m src.train --task seg --backbone mobilenet_v2 --epochs 40 --img 512 --batch 8 --lr 3e-4 --loss dice_bce --early-stop 8`
- Infer:
  - `python -m src.infer --input data/test/img.png --model models/unet_mbv2.onnx --tile 512 --stride 256 --out runs/img_overlay.png --save-heatmap`
- Serve:
  - `python -m src.serve --port 7860`

Each should print a short summary and write artifacts under `reports/` or `runs/`.

---

## 9) Benchmarking & Reports

- Save **per-experiment** JSON/CSV with: dataset split, model name, params (MB), throughput (tiles/s), AUROC, Dice, notes.
- Maintain `reports/metrics/benchmark.csv` as the single source-of-truth comparison table.
- Plot small, legible figures into `reports/figures/` and reference them in `README.md`.

---

## 10) Web App Requirements

- Gradio app must show:
  - Upload (image/ZIP)
  - Original image
  - Heatmap overlay with opacity slider
  - OK/NG score + confidence
  - Download overlay + JSON stats (area, bbox, mean score)
- Provide minimal instructions on the page.
- Ensure it handles non-square and large images via tiling.

---

## 11) Packaging & Release

- Export best model to ONNX; try dynamic quantization; record size and latency deltas.
- Add a one-liner run:
  - `make setup && make demo` (create a `Makefile` with these)
- Release checklist (`RELEASE.md`):
  - Re-run smoke test
  - Verify metrics table
  - Confirm README instructions from clean venv
  - Include MODEL_CARD.md

---

## 12) Progress & Communication

- Update `progress.md` at the end of each task:

| Date | Task | Status | Notes |
|------|------|--------|-------|
| Day 3 | MVP demo (OK/NG + heatmap) |  | Link to reports/figures and latency CSV |

- When blocked, print:
  - failing command
  - error trace (first/last 20 lines)
  - proposed fix; implement if safe and re-run

---

## 13) Day-by-Day Targets (Reference)

- **Day 1:** Ingest + tile + classical baseline + Gradio stub
- **Day 2:** Anomaly baseline + eval (AUROC e 0.80)
- **Day 3:** Ship MVP (OK/NG + heatmap) + README quickstart
- **Days 45:** U-Net (if labels) or refine anomaly; hit Dice e 0.55 or AUROC e 0.90
- **Day 6:** Benchmarks, ablations, uncertainty maps
- **Day 7:** ONNX + quantization; batch inference; CSV exports
- **Day 8:** UX polish and stats
- **Day 9:** Robustness tests; finalize metrics
- **Day 10:** Model card, packaging, demo artifacts

---

## 14) When Asked to "Run This File"

- Prefer **module execution**: `python -m src.<module> ...`
- Print a short summary banner with the config used.
- Save artifacts and paths, then append a row to `progress.md` if applicable.

---

By following this guide, you (Claude) should be able to **execute the project end-to-end**, keeping it reproducible, auditable, and presentable.
