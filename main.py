import math
import os
import shutil
import argparse
import cv2
import torch
import torch.optim as optim
from pathlib import Path
import numpy as np

from bootstrap import ClassicalPipeline
from model import ResAttentionUNet
from active_learning import SelectionEngine
from oracle_ui import OracleUI
from trainer import VerifiedDataset, FeedbackRefinement, train_model

# Defaults — override any of these from the command line (see --help)
DEFAULT_MIN_DIAMETER = 2    # minimum blob diameter in pixels  (area ≈ π*(d/2)²)
DEFAULT_MAX_DIAMETER = 8   # maximum blob diameter in pixels
DEFAULT_CONTRAST    = 40        # min local contrast (0–255); raise to reduce false positives
DEFAULT_SCALE       = 20.0      # background Gaussian sigma (px); should exceed blob radius
DEFAULT_PRE_SMOOTH  = 1.0      # pre-smoothing sigma (px)
DEFAULT_CIRCULARITY = 0.8      # min circularity (0 = off, 1 = perfect circle)
DEFAULT_DILATION    = 0        # pixels to expand each contour outward (0 = off)
DEFAULT_METHOD      = "local_contrast"  # detection method: local_contrast | tophat | both


def _detect_local_contrast(smoothed, contrast, scale):
    """
    Gaussian background subtraction.
    Fast and sensitive, but background estimate is pulled darker when
    dislocations are dense — can miss loops in crowded regions.
    """
    background = cv2.GaussianBlur(smoothed, (0, 0), sigmaX=scale, sigmaY=scale)
    diff = cv2.subtract(background, smoothed)
    _, binary = cv2.threshold(diff, int(contrast), 255, cv2.THRESH_BINARY)
    return binary


def _detect_tophat(smoothed, contrast, max_diameter):
    """
    Black top-hat transform.
    Uses morphological closing (local max then local min) instead of averaging,
    so it is completely unaffected by how many dislocations are present.
    Kernel size = max_diameter, so only dark features smaller than that respond.
    """
    k = max(3, int(max_diameter) | 1)   # odd kernel >= 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(smoothed, cv2.MORPH_BLACKHAT, kernel)
    _, binary = cv2.threshold(tophat, int(contrast), 255, cv2.THRESH_BINARY)
    return binary


def make_algorithm(
    min_diameter, max_diameter, contrast, scale, pre_smooth,
    circularity, dilation, method=DEFAULT_METHOD,
):
    """
    Returns a bootstrap detection function with all parameters baked in.

    Methods
    -------
    local_contrast (default)
        Gaussian background subtraction.  Good general-purpose detector.
        Can under-detect in crowded fields where many loops pull the
        background estimate darker.

    tophat
        Black top-hat morphological transform.  Detects dark spots
        smaller than max_diameter regardless of how many are present.
        Robust for dense dislocation fields.

    both
        Union of local_contrast and tophat results.  Most sensitive;
        use --circularity to filter noise.
    """
    def algorithm(img: np.ndarray) -> np.ndarray:
        min_area = math.pi * (min_diameter / 2) ** 2
        max_area = math.pi * (max_diameter / 2) ** 2

        smoothed = cv2.GaussianBlur(img, (0, 0), sigmaX=pre_smooth, sigmaY=pre_smooth)

        if method == "local_contrast":
            binary = _detect_local_contrast(smoothed, contrast, scale)
        elif method == "tophat":
            binary = _detect_tophat(smoothed, contrast, max_diameter)
        elif method == "both":
            lc = _detect_local_contrast(smoothed, contrast, scale)
            th = _detect_tophat(smoothed, contrast, max_diameter)
            binary = cv2.bitwise_or(lc, th)
        else:
            raise ValueError(f"Unknown method '{method}'. Choose: local_contrast, tophat, both")

        # Remove isolated single-pixel speckle
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(img)
        for c in contours:
            area = cv2.contourArea(c)
            if not (min_area <= area <= max_area):
                continue
            if circularity > 0:
                perimeter = cv2.arcLength(c, True)
                if perimeter == 0:
                    continue
                if (4 * math.pi * area / perimeter ** 2) < circularity:
                    continue
            cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)

        if dilation > 0:
            dil_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * dilation + 1, 2 * dilation + 1))
            mask = cv2.dilate(mask, dil_kernel, iterations=1)

        return mask

    return algorithm

def main(args):
    # 1. Define Directories
    BASE_DIR = Path("active_learning_data")
    RAW_DIR = BASE_DIR / "cropped"
    UNLABELED_DIR = BASE_DIR / "unlabeled"
    PENDING_DIR = BASE_DIR / "pending_review"
    VERIFIED_DIR = BASE_DIR / "verified_dataset"
    REJECTED_DIR = BASE_DIR / "rejected"

    for d in [RAW_DIR, UNLABELED_DIR, PENDING_DIR, VERIFIED_DIR, REJECTED_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Check phase
    num_unlabeled = len(list(UNLABELED_DIR.glob("*.*")))
    num_verified = len(list((VERIFIED_DIR / "images").glob("*.*")))
    num_pending = len(list((PENDING_DIR / "images").glob("*.*")))

    print("--- Active Learning Loop Status ---")
    print(f"Verified: {num_verified} | Unlabeled: {num_unlabeled} | Pending Review: {num_pending}")
    
    # 2. Bootstrap if needed
    if num_pending == 0 and num_verified == 0:
        print("Bootstrapping to generate first proposals...")
        stride_note = f"  frame_stride={args.frame_stride}" if args.frame_stride > 1 else ""
        print(f"  min_diameter={args.min_diameter}px  max_diameter={args.max_diameter}px  "
              f"contrast={args.contrast}  scale={args.scale}  "
              f"pre_smooth={args.pre_smooth}  circularity={args.circularity}{stride_note}")
        algorithm = make_algorithm(
            min_diameter=args.min_diameter,
            max_diameter=args.max_diameter,
            contrast=args.contrast,
            scale=args.scale,
            pre_smooth=args.pre_smooth,
            circularity=args.circularity,
            dilation=args.dilation,
            method=args.method,
        )
        pipeline = ClassicalPipeline(
            raw_data_dir=str(RAW_DIR),
            output_dir=str(PENDING_DIR),
            algorithm_fn=algorithm
        )
        pipeline.process_all(frame_stride=args.frame_stride)
        print("Bootstrap complete. Please run the UI to verify initial proposals.")
        return

    # --train: move any remaining pending images back to unlabeled, then train
    if args.train and num_pending > 0:
        pending_images = list((PENDING_DIR / "images").glob("*.*"))
        for img_path in pending_images:
            shutil.move(str(img_path), str(UNLABELED_DIR / img_path.name))
        # Clean up leftover masks/overlays for moved images
        for subdir in ("masks", "overlays"):
            for f in (PENDING_DIR / subdir).glob("*.*"):
                f.unlink(missing_ok=True)
        moved = len(pending_images)
        print(f"Moved {moved} unannotated pending image(s) back to unlabeled.")
        num_pending = 0
        num_unlabeled += moved

    # 3. If there are verified samples and nothing left to annotate, train
    if num_verified > 0 and num_pending == 0:
        CHECKPOINT_DIR = BASE_DIR / "checkpoints"
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        CHECKPOINT_PATH = CHECKPOINT_DIR / "model.pt"

        print("\n--- Training Model ---")
        dataset = VerifiedDataset(str(VERIFIED_DIR))
        model = ResAttentionUNet(n_channels=1, n_classes=1, dropout_rate=0.3)
        model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        # Resume from checkpoint if one exists
        if CHECKPOINT_PATH.exists():
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            print(f"Resumed from checkpoint (round {checkpoint.get('round', '?')}, "
                  f"{checkpoint.get('num_verified', '?')} verified samples).")
        else:
            print("No checkpoint found — training from scratch.")

        refiner = FeedbackRefinement(model, optimizer, device)

        # Seed replay buffer with all currently verified examples
        added = refiner.add_approved_from_dir(VERIFIED_DIR)
        if added:
            print(f"Loaded {added} verified examples into replay buffer.")

        # Apply contrastive steps for any previously rejected proposals
        penalised = refiner.apply_contrastive_from_dir(REJECTED_DIR)
        if penalised:
            print(f"Applied contrastive penalty for {penalised} rejected proposals.")

        model, trained_optimizer = train_model(
            model, dataset,
            max_epochs=100, patience=10, lr=1e-4, device=device,
            feedback_refiner=refiner, refiner_steps_per_epoch=5,
        )

        # Save checkpoint — use trained_optimizer (created inside train_model)
        # so we capture the actual post-training optimizer state, not the stale
        # pre-training one.
        prior_round = checkpoint.get("round", 0) if CHECKPOINT_PATH.exists() else 0
        round_num = prior_round + 1
        torch.save({
            "model":        model.state_dict(),
            "optimizer":    trained_optimizer.state_dict(),
            "round":        round_num,
            "num_verified": num_verified,
        }, CHECKPOINT_PATH)
        print(f"Checkpoint saved → {CHECKPOINT_PATH}  (round {round_num})")

        if num_unlabeled > 0:
            print("\n--- Running Active Learning Engine ---")
            engine = SelectionEngine(model, str(UNLABELED_DIR), str(PENDING_DIR), device=device)
            engine.run_selection(
                top_k=args.al_top_k,
                thresholds=[0.4, 0.5, 0.6],
                n_passes=10,
                sample_size=args.al_sample_size,
            )
            print("Active learning inference complete. Please run the UI to verify uncertain proposals.")
        else:
            print("\nNo unlabeled images to score — training complete.")
            print("To continue: run with --train after adding more images, or run --reset to start fresh.")
        return

    # 4. If pending review has data, launch UI
    if num_pending > 0:
        print("\nOpening Oracle UI. Please verify pending proposals in the Desktop window.")
        ui = OracleUI(
            review_dir=str(PENDING_DIR),
            verified_dir=str(VERIFIED_DIR),
            rejected_dir=str(REJECTED_DIR)
        )
        ui.launch()

def run_size_test(args):
    """
    Visualizes min and max feature sizes on a full image canvas and a single patch,
    side by side, so you can verify area parameters are correct.
    """
    import random
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    IMAGE_SIZE = 1024
    PATCH_SIZE = 128

    min_radius = max(1, args.min_diameter // 2)
    max_radius = max(1, args.max_diameter // 2)

    print(f"Image size:     {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Min diameter:   {args.min_diameter} px  (r={min_radius} px)")
    print(f"Max diameter:   {args.max_diameter} px  (r={max_radius} px)")

    def draw_canvas(size, title):
        canvas = np.full((size, size), 40, dtype=np.uint8)  # dark gray background
        cx, cy = size // 2, size // 2
        # Draw max circle (red) then min circle (blue) on top
        cv2.circle(canvas, (cx, cy), max_radius, 220, -1)
        cv2.circle(canvas, (cx, cy), min_radius, 120, -1)
        return canvas

    full_canvas = draw_canvas(IMAGE_SIZE, "Full image")
    patch_canvas = draw_canvas(PATCH_SIZE, "Patch")

    # Try to load a random real sample from the pipeline data (raw_data first, then pipeline dirs)
    sample_patch = None
    sample_patch_path = None
    for search_dir in [
        Path("active_learning_data/pending_review/images"),
        Path("active_learning_data/unlabeled"),
        Path("active_learning_data/verified_dataset/images"),
    ]:
        candidates = sorted(search_dir.glob("*.png")) + sorted(search_dir.glob("*.tif"))
        if candidates:
            sample_patch_path = random.choice(candidates)
            sample_patch = cv2.imread(str(sample_patch_path), cv2.IMREAD_GRAYSCALE)
            break

    ncols = 3 if sample_patch is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(3 * ncols, 3))

    axes[0].imshow(full_canvas, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Full image ({IMAGE_SIZE}x{IMAGE_SIZE})")
    axes[0].axis("off")

    axes[1].imshow(patch_canvas, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Patch ({PATCH_SIZE}x{PATCH_SIZE})")
    axes[1].axis("off")

    if sample_patch is not None:
        axes[2].imshow(sample_patch, cmap="gray")
        axes[2].set_title(f"Random sample: {sample_patch_path.name}")
        axes[2].axis("off")
        print(f"Random sample: {sample_patch_path}")

    legend = [
        mpatches.Patch(color="white",     label=f"Min diameter: {args.min_diameter} px  (r={min_radius} px)"),
        mpatches.Patch(color="lightgray", label=f"Max diameter: {args.max_diameter} px  (r={max_radius} px)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=10, framealpha=0.8)
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = "size_test.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reset",        action="store_true", help="Delete all pipeline data (unlabeled, pending_review, verified_dataset, rejected).")
    parser.add_argument("--test",         action="store_true", help="Visualize min/max feature sizes on full image and patch canvas.")
    parser.add_argument("--train",        action="store_true", help="Move remaining pending images back to unlabeled and proceed to training now.")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Only bootstrap every Nth frame (e.g. 7 = every 7th). "
                             "Reduces redundancy in temporally correlated TEM sequences.")
    # Detection parameters (used by bootstrap and --test)
    parser.add_argument("--min-diameter", type=int, default=DEFAULT_MIN_DIAMETER, help="Min blob diameter in pixels (e.g. 8).")
    parser.add_argument("--max-diameter", type=int, default=DEFAULT_MAX_DIAMETER, help="Max blob diameter in pixels (e.g. 33).")
    parser.add_argument("--contrast",    type=int,   default=DEFAULT_CONTRAST,    help="Min local contrast (0–255). Raise to reduce false positives.")
    parser.add_argument("--scale",       type=float, default=DEFAULT_SCALE,       help="Background Gaussian sigma (px). Should exceed blob radius.")
    parser.add_argument("--pre-smooth",  type=float, default=DEFAULT_PRE_SMOOTH,  help="Pre-smoothing Gaussian sigma (px) to suppress sensor noise.")
    parser.add_argument("--circularity", type=float, default=DEFAULT_CIRCULARITY, help="Min circularity 0–1 (0 = disabled, 1 = perfect circle).")
    parser.add_argument("--dilation",    type=int,   default=DEFAULT_DILATION,    help="Expand each detected contour outward by this many pixels (0 = off).")
    parser.add_argument("--method",      type=str,   default=DEFAULT_METHOD,
                        choices=["local_contrast", "tophat", "both"],
                        help="Detection method. 'local_contrast' = Gaussian background subtraction "
                             "(can miss loops in dense fields). 'tophat' = morphological black top-hat "
                             "(robust to density). 'both' = union of both (most sensitive).")
    # Active learning parameters
    parser.add_argument("--al-top-k",      type=int, default=10,
                        help="Number of uncertain images to select for oracle review each round.")
    parser.add_argument("--al-sample-size", type=int, default=-1,
                        help="Randomly sample this many unlabeled images for uncertainty scoring "
                             "(-1 = 20%% of pool, 0 = score all). Useful when the unlabeled pool is large.")
    args = parser.parse_args()

    if args.reset:
        BASE_DIR = Path("active_learning_data")
        dirs_to_clear = [
            BASE_DIR / "unlabeled",
            BASE_DIR / "pending_review",
            BASE_DIR / "verified_dataset",
            BASE_DIR / "rejected",
            BASE_DIR / "checkpoints",
        ]
        for d in dirs_to_clear:
            if d.exists():
                shutil.rmtree(d)
                print(f"Deleted: {d}")
        print("Reset complete. raw_data has been preserved.")
    elif args.test:
        run_size_test(args)
    else:
        main(args)
