#!/usr/bin/env python3
"""CLI for lane-specific bird's-eye-view homography."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .lane_homography import lane_homography

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Lane-only homography (bird's-eye view).")
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=REPO_ROOT / "output" / "homography",
    )
    parser.add_argument("--dash_index", type=int, default=2)
    parser.add_argument("--inset", type=float, default=0.0)
    parser.add_argument("--out_w", type=int, default=300)
    parser.add_argument("--out_h", type=int, default=900)
    parser.add_argument("--roi_top", type=float, default=0.25)
    parser.add_argument("--contrast", type=int, default=35)
    parser.add_argument("--v_min", type=int, default=90)
    parser.add_argument("--s_max", type=int, default=60)
    parser.add_argument("--max_asym", type=float, default=1.8)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        sys.exit(f"Cannot read image: {args.image}")

    try:
        result = lane_homography(
            image,
            dash_index=args.dash_index,
            inset=args.inset,
            out_w=args.out_w,
            out_h=args.out_h,
            roi_top_frac=args.roi_top,
            contrast=args.contrast,
            s_max=args.s_max,
            v_min=args.v_min,
            debug=args.debug,
            max_asym=args.max_asym,
        )
    except RuntimeError as error:
        sys.exit(str(error))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_dir / "birdseye.png"), result["warped"])
    np.save(str(args.out_dir / "H.npy"), result["H"])
    if args.debug:
        cv2.imwrite(str(args.out_dir / "debug_overlay.png"), result["debug"])
        cv2.imwrite(str(args.out_dir / "debug_mask.png"), result["mask"])

    print("Left line :", result["info"]["left"]["type"])
    print("Right line:", result["info"]["right"]["type"])
    if result["mirrored_side"]:
        print(f"Note: {result['mirrored_side']} boundary was mirrored from the other side.")
    print(f"y_bottom = {result['y_bot']}, y_top = {result['y_top']}")
    print("Trapezium (TL, TR, BR, BL):\n", result["src"])
    print("Saved to", args.out_dir)


if __name__ == "__main__":
    main()
