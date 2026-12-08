#!/usr/bin/env python3
"""Download required model files for local runs or deployment.

This keeps large weights out of git. By default it downloads MobileSAM.
YOLO checkpoints can be downloaded from a URL you provide (GitHub Release/HF).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOBILESAM_URL = os.environ.get(
    "MOBILESAM_URL",
    "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
)
DEFAULT_YOLO_URL = os.environ.get("PAVEMENT_DEFAULT_MODEL_URL", "")


def download(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"exists  {dest.relative_to(ROOT)}")
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"download {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "pavement-ai-model-download"})
    with urllib.request.urlopen(req, timeout=60) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)
    print(f"saved   {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Download MobileSAM and default YOLO model")
    parser.add_argument("--sam", action="store_true", help="Download MobileSAM checkpoint")
    parser.add_argument("--yolo-url", default=DEFAULT_YOLO_URL, help="URL for the default YOLO .pt checkpoint")
    parser.add_argument(
        "--yolo-dest",
        default="runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt",
        help="Destination path relative to repo root for the YOLO checkpoint",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    want_sam = args.sam or args.all or not (args.sam or args.all or args.yolo_url)
    if want_sam:
        download(MOBILESAM_URL, ROOT / "models/mobile_sam.pt", force=args.force)

    if args.all or args.yolo_url:
        if not args.yolo_url:
            print(
                "No YOLO URL provided. Pass --yolo-url or set PAVEMENT_DEFAULT_MODEL_URL.\n"
                "Host the selected best.pt in a GitHub Release/Hugging Face model repo and use its direct URL.",
                file=sys.stderr,
            )
            return 2
        download(args.yolo_url, ROOT / args.yolo_dest, force=args.force)

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
