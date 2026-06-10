import os
import cv2
import glob
import numpy as np
from typing import Callable, List, Tuple
from pathlib import Path
from patch_utils import extract_patches


class ClassicalPipeline:
    """
    Classical CV pipeline to bootstrap the first dataset for active learning.
    Takes a directory of raw TEM images, runs an existing algorithm on the
    FULL image (to avoid splitting detections at patch boundaries), then
    crops the resulting mask into 128×128 patches for the Oracle UI.

    Only patches that contain at least one detected contour are saved —
    empty patches are skipped so the oracle doesn't waste time on them.
    """

    PATCH_SIZE = 128

    def __init__(
        self,
        raw_data_dir: str,
        output_dir: str,
        algorithm_fn: Callable[[np.ndarray], np.ndarray],
    ):
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir   = Path(output_dir)
        self.algorithm_fn = algorithm_fn

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "masks").mkdir(exist_ok=True)
        (self.output_dir / "overlays").mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def process_all(self, frame_stride: int = 1):
        """
        Process images in raw_data_dir.

        Args:
            frame_stride: Only process every Nth image (e.g. 7 = every 7th frame).
        """
        image_paths = sorted(glob.glob(str(self.raw_data_dir / "*.*")))
        image_paths = [
            p for p in image_paths
            if p.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        ]

        if frame_stride > 1:
            image_paths = image_paths[::frame_stride]
            print(f"Frame stride {frame_stride}: selected {len(image_paths)} images.")
        else:
            print(f"Found {len(image_paths)} images to bootstrap.")

        for img_path_str in image_paths:
            self._process_single_image(Path(img_path_str))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_single_image(self, img_path: Path):
        img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            print(f"Warning: Could not read {img_path}")
            return

        h, w  = img_gray.shape
        stem  = img_path.stem
        ps    = self.PATCH_SIZE

        # --- Run detection on the FULL image ---
        # This prevents loops near patch boundaries from being split in two.
        full_mask = self.algorithm_fn(img_gray)
        full_mask = (full_mask > 0).astype(np.uint8) * 255

        # --- Crop into patches ---
        img_patches  = extract_patches(img_gray,  (ps, ps), (ps, ps))
        mask_patches = extract_patches(full_mask, (ps, ps), (ps, ps))

        saved   = 0
        skipped = 0

        for (patch_img, x, y), (patch_mask, mx, my) in zip(img_patches, mask_patches):
            # Only save patches that contain at least one detected contour
            contours, _ = cv2.findContours(
                patch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                skipped += 1
                continue

            # Build overlay
            overlay = cv2.cvtColor(patch_img, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

            patch_name = f"{stem}_patch_x{x}_y{y}"
            cv2.imwrite(str(self.output_dir / "images"   / f"{patch_name}.png"),         patch_img)
            cv2.imwrite(str(self.output_dir / "masks"    / f"{patch_name}.png"),         patch_mask)
            cv2.imwrite(str(self.output_dir / "overlays" / f"{patch_name}_overlay.png"), overlay)
            saved += 1

        total_contours = len(cv2.findContours(
            full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0])
        print(
            f"  {img_path.name}: {total_contours} contours → "
            f"{saved} patches saved, {skipped} empty patches skipped"
        )
