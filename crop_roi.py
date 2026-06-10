"""
crop_roi.py — interactively define a polygon ROI and black out everything outside it.

Usage:
    python active_learning/crop_roi.py --image-dir active_learning_data/raw_data/
    python active_learning/crop_roi.py --image-dir active_learning_data/raw_data/ --out-dir active_learning_data/cropped/
    python active_learning/crop_roi.py --image path/to/single.png

Controls:
    Left-click     Add polygon vertex
    Right-click    Remove last vertex
    Enter / Space  Confirm ROI and apply to all images
    R              Reset polygon
    Escape         Quit without saving
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _collect_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _draw_overlay(frame: np.ndarray, pts: list[tuple[int, int]]) -> np.ndarray:
    canvas = frame.copy()
    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False,
                      color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)
    if len(pts) >= 3:
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], color=(0, 255, 0))
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, canvas)
    for p in pts:
        cv2.circle(canvas, p, 4, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    return canvas


def select_roi(reference_image: np.ndarray) -> list[tuple[int, int]] | None:
    """Show reference_image in a window; return polygon vertices or None if cancelled."""
    pts: list[tuple[int, int]] = []
    confirmed = [False]
    cancelled = [False]
    win = "ROI Selector"

    display = reference_image.copy()
    if display.ndim == 2:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

    def on_mouse(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            cv2.imshow(win, _draw_overlay(display, pts))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()
            cv2.imshow(win, _draw_overlay(display, pts))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, display)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):  # Enter or Space
            if len(pts) < 3:
                print("Need at least 3 points to define a polygon.")
                continue
            confirmed[0] = True
            break
        elif key == ord("r"):
            pts.clear()
            cv2.imshow(win, display)
        elif key == 27:  # Escape
            cancelled[0] = True
            break

    cv2.destroyAllWindows()
    return None if cancelled[0] else pts


def apply_roi(image: np.ndarray, pts: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    result = image.copy()
    if result.ndim == 3:
        result[mask == 0] = 0
    else:
        result[mask == 0] = 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactively mask a polygon ROI; blacks out the rest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image-dir", type=Path, help="Directory of images to process.")
    group.add_argument("--image", type=Path, help="Single image to process.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: <image-dir>/roi_masked/ or next to single image).")
    args = parser.parse_args()

    if args.image:
        images = [args.image]
        default_out = args.image.parent / "roi_masked"
    else:
        images = _collect_images(args.image_dir)
        if not images:
            print(f"No images found in {args.image_dir}")
            sys.exit(1)
        default_out = args.image_dir / "roi_masked"

    out_dir = args.out_dir or default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use first image as reference for ROI selection
    reference = cv2.imread(str(images[0]), cv2.IMREAD_UNCHANGED)
    if reference is None:
        print(f"Could not read reference image: {images[0]}")
        sys.exit(1)

    print(f"Reference image: {images[0].name}  ({reference.shape[1]}×{reference.shape[0]})")
    print("Draw your ROI polygon in the window, then press Enter.")

    pts = select_roi(reference)
    if pts is None:
        print("Cancelled.")
        sys.exit(0)

    print(f"ROI confirmed with {len(pts)} vertices. Applying to {len(images)} image(s)...")

    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  Skipping unreadable image: {img_path.name}")
            continue
        masked = apply_roi(img, pts)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), masked)
        print(f"  Saved {out_path.name}")

    print(f"\nDone. {len(images)} image(s) written to {out_dir}")


if __name__ == "__main__":
    main()
