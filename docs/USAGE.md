# Usage

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # install a CUDA build of torch first if you have a GPU
```

DINOv2 weights are fetched from `facebookresearch/dinov2` through `torch.hub` on
first use (~85 MB).

## Data

The Kermany paediatric chest X-ray dataset is public on Kaggle
(`paultimothymooney/chest-xray-pneumonia`, 2.3 GB). `kagglehub` downloads it
without credentials:

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'))"
python scripts/prepare_data.py --src <printed path>/chest_xray --out data/cache
```

`prepare_data.py` merges the official `train/` and `val/` folders, splits them
by patient (90/10, stratified by class), also writes the v1 image-level split
for the leakage study, and caches 256x256 arrays (raw and CLAHE) to
`data/cache/`. It takes about three minutes.

## Training and evaluation

```bash
python scripts/train.py --config configs/gcaf.yaml
python scripts/train.py --config configs/ablations/frozen.yaml
python scripts/train.py --config configs/gcaf.yaml --set train.epochs=5 --set name=quick
```

Each run writes `runs/<name>/` with the EMA checkpoint, per-epoch history,
validation/test logits and `metrics.json`. Temperature, threshold and the
referral cut-off are fitted on validation data only.

To reproduce everything in the paper (about four hours on an RTX 4060 laptop GPU):

```bash
bash scripts/run_all.sh
```

then rebuild the tables, figures and `paper/results.tex`:

```bash
python scripts/analyze.py
python scripts/explain.py --run runs/gcaf --n 2
python scripts/draw_architecture.py
```

## Single-image prediction

```bash
python scripts/predict.py --run runs/gcaf --image some_xray.jpeg --save overlay.png
```

prints the calibrated probability, the decision at the validation threshold,
and whether the case should be referred because of high uncertainty.

## Old checkpoints

`cxrfusion.models.FusionV1` keeps the semester 6 attribute names, so
`outputs_c/best_model_ema.pt` from the original notebook loads with
`model.load_state_dict(torch.load(path))`.

## Tests

```bash
python -m pytest -q
```

The tests use a small stub ViT and need neither the dataset nor the DINOv2 download.

## Paper

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
