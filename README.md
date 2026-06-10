# Dislocation Active Learning

A human-in-the-loop active learning pipeline for segmenting dislocations in Transmission Electron Microscopy (TEM) images. The model learns from minimal human-verified labels, iteratively asking for feedback only on the images it finds most ambiguous.

---

## Motivation

Counting and tracking dislocation loops in TEM image sequences is central to understanding how materials respond to radiation damage, mechanical stress, and heat. Manual annotation is the bottleneck: an expert must outline each loop frame by frame — a task that is both time-intensive and requires domain knowledge.

Classical computer vision (local-contrast thresholding) can automate the initial detection, but it is brittle: parameters that work for one sample or magnification often fail on another, and no feedback mechanism exists to improve it over time.

**Active learning** solves this by combining the best of both worlds:

1. A classical CV algorithm bootstraps the first batch of proposals cheaply — no labels required.
2. A human oracle quickly accepts or corrects those proposals in an interactive UI.
3. A neural network trains on the verified labels and learns the nuances the classical algorithm misses.
4. The trained model then scores every unlabeled image by **uncertainty** (using Monte Carlo Dropout) and sends only the most confusing images back to the oracle.
5. Steps 3–4 repeat, and the model improves rapidly with each round while the total annotation effort stays low.

In practice, this means a researcher can go from zero labels to a well-calibrated segmentation model with a few focused review sessions rather than exhaustive frame-by-frame annotation.

---

## Architecture

The segmentation network is a **Residual Attention U-Net** (`ResAttentionUNet` in `model.py`):

- **Residual blocks** (Kaiming Normal init) provide stable gradient flow through the deep encoder-decoder.
- **Attention gates** (Oktay et al. 2018) in every decoder stage learn to suppress irrelevant background and focus on dislocation contrast.
- **MC Dropout** throughout the network acts as a Bayesian approximation: running multiple stochastic forward passes at inference time yields a distribution over predictions, whose entropy is used as an uncertainty score.
- **Pessimistic output bias** (`−2.0`) prevents the model from flooding sparse, class-imbalanced images with false positives at initialization.

Training uses a **combined Dice + Focal loss** to handle extreme class imbalance (dislocation pixels are rare relative to background):

- *Dice loss* provides global shape supervision (penalizes missing whole blobs).
- *Focal loss* (Lin et al. 2017) down-weights confident background predictions, forcing the model to focus on the hard, rare dislocation pixels.

---

## Pipeline overview

```
raw_data/
    │
    ▼
[1. Bootstrap]  classical CV → initial binary masks
    │
    ▼
[2. Oracle UI]  human accepts / corrects individual contours
    │
    ▼
[3. Train]  ResAttentionUNet trains on verified labels
    │        (+ contrastive penalty for rejected proposals)
    ▼
[4. Active Learning]  MC Dropout uncertainty → top-K uncertain
    │                 images sent back to oracle
    └─────────────── repeat until satisfied ──────────────────┐
                                                               │
                                                         [5. Infer / Track]
```

---

## Directory structure (at runtime)

```
active_learning_data/
  raw_data/          ← put your TEM images here
  unlabeled/         ← raw images copied here for the active learning loop
  pending_review/
    images/          ← patches waiting for oracle review
    masks/           ← model or bootstrap proposals (binary, one per threshold)
    overlays/        ← colour overlays for display
  verified_dataset/
    images/          ← oracle-accepted patches
    masks/           ← corrected binary masks
  rejected/
    images/          ← oracle-rejected patches (used for contrastive training)
    masks/
  checkpoints/
    model.pt         ← saved model weights + optimizer state
  tracking/          ← output of track.py
```

---

## Setup

```bash
pip install -r requirements.txt
```

> `tkinter` is required for the Oracle UI and ships with most Python distributions. On Linux, install it with `sudo apt install python3-tk` if missing.

---

## Step-by-step usage

### 0. Prepare your data

Copy your TEM images (PNG, JPEG, or TIFF) into `active_learning_data/raw_data/`. Then copy or symlink the same images into `active_learning_data/unlabeled/` — the bootstrap reads from `raw_data/`, while the active learning loop consumes from `unlabeled/`.

```bash
mkdir -p active_learning_data/raw_data active_learning_data/unlabeled
cp /path/to/your/images/*.png active_learning_data/raw_data/
cp /path/to/your/images/*.png active_learning_data/unlabeled/
```

**Optional — mask a region of interest first:**

If your images contain scalebars, apertures, or other artefacts outside the sample area, use `crop_roi.py` to black them out before bootstrapping:

```bash
python crop_roi.py --image-dir active_learning_data/raw_data/
# Left-click to add polygon vertices, Enter to confirm, then images are saved to raw_data/roi_masked/
```

---

### 1. Bootstrap — generate first proposals with classical CV

The bootstrap runs a local-contrast thresholding algorithm over all images in `raw_data/`, patches them into 128×128 tiles, and writes the proposals to `pending_review/` for oracle inspection.

```bash
python main.py
```

Key detection parameters (run `python main.py --help` for all options):

| Flag | Default | Effect |
|---|---|---|
| `--min-size` | `0.00025` | Minimum blob area as fraction of image |
| `--max-size` | `0.00144` | Maximum blob area as fraction of image |
| `--contrast` | `30` | Minimum local contrast (0–255); raise to reduce false positives |
| `--scale` | `5.0` | Background Gaussian sigma (px); should exceed the blob radius |
| `--circularity` | `0.3` | Minimum circularity (0 = off, 1 = perfect circle) |
| `--dilation` | `0` | Expand detected contours outward by this many pixels |

To visualize what `--min-size` and `--max-size` look like at your image resolution before committing:

```bash
python main.py --test --min-size 0.00025 --max-size 0.00144
```

---

### 2. Oracle UI — review bootstrap proposals

```bash
python main.py
```

The script automatically detects that proposals are waiting in `pending_review/` and launches the Oracle UI. The window shows:

- **Left panel**: original TEM patch (grayscale).
- **Right panel**: proposed contours overlaid — green = selected (keep), red = deselected (drop).

**Controls:**

| Action | How |
|---|---|
| Toggle a contour on/off | Left-click it |
| Accept (save selected contours as mask) | `↑` or Accept button |
| Reject (discard entire image) | `↓` or Reject button |
| Toggle fill-screen zoom | Zoom button |

Accepted images go to `verified_dataset/`; rejected images go to `rejected/` (their proposals are used for contrastive training in the next round).

Repeat until the queue is empty.

---

### 3. Train the model

Once you have verified labels, train the model:

```bash
python main.py --train
```

The `--train` flag moves any remaining un-reviewed pending images back to `unlabeled/` and then:

1. Loads all verified image/mask pairs into the training dataset.
2. Applies contrastive penalty steps for any rejected proposals.
3. Trains `ResAttentionUNet` with early stopping (patience = 8 epochs, max 100 epochs).
4. Saves a checkpoint to `active_learning_data/checkpoints/model.pt`.

Training resumes from the checkpoint on subsequent rounds — you never lose previous progress.

---

### 4. Active learning — select the most uncertain images

After training, running `main.py` again (without `--train`) detects the checkpoint and unlabeled images, then:

1. Runs **MC Dropout inference** (10 stochastic passes) on every unlabeled patch.
2. Computes pixel-entropy uncertainty for each patch.
3. Moves the **top-5 most uncertain** patches to `pending_review/` with multiple threshold proposals (0.4, 0.5, 0.6) for the oracle to choose from.

```bash
python main.py
# → "Running Active Learning Engine..."
# → Oracle UI opens automatically with the uncertain proposals
```

---

### 5. Iterate

After each oracle session, run `python main.py --train` to retrain, then `python main.py` to run the next active learning round. Each round the model improves and uncertainty scores drop — you will find yourself approving more proposals with fewer corrections over time.

To start completely fresh (preserving your raw data):

```bash
python main.py --reset
```

---

## Inference on a single image

Once a checkpoint exists, run the model on any image and display the probability map alongside detections:

```bash
python infer.py --image path/to/image.png
python infer.py --image path/to/image.png --threshold 0.4 --save result.png
```

The output figure shows the original image, the detection overlay (green contours), and the raw probability heatmap.

---

## Tracking dislocations across a frame sequence

`track.py` runs the model over an ordered sequence of TEM images and links detections across frames using a **diameter-gated Hungarian matcher**:

- A detection can only be matched to a track within one equivalent diameter of its predicted position.
- Tracks must appear in **5 consecutive frames** before being confirmed (suppresses single-frame noise).
- A **3-frame grace period** with velocity extrapolation handles brief false negatives.
- A **40-frame graveyard** allows tracks to be revived after longer contrast dropouts.

```bash
python track.py --image-dir active_learning_data/raw_data/ --out-dir results/
```

Outputs written to `--out-dir`:

| File | Contents |
|---|---|
| `masks/` | Binary segmentation mask per frame |
| `overlays/` | Original image + confirmed contours |
| `tracks/` | Colour-coded track map with trajectory lines |
| `colorized/` | Each blob coloured by track ID |
| `tracks.csv` | Per-frame detection records (confirmed tracks only) |
| `track_summary.csv` | One row per track: lifespan, total path, displacement, mean diameter, mean velocity |
| `loop_stats.csv` | Per-frame aggregate statistics (loop count, average size) |

To include grain boundary distances in the CSV output, provide a `grain_boundaries.json` file (a list of `[[x1,y1],[x2,y2]]` line segments):

```bash
python track.py --gb-path grain_boundaries.json
```
