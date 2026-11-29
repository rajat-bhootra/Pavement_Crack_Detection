#!/usr/bin/env python3
"""
Lane-specific bird's-eye-view (homography) from a road image.

Assumptions
-----------
* Camera sits roughly in the centre of the lane, looking forward.
* The lane is bounded by white markings: each side is dashed, solid or absent.

What it does
------------
1. Builds a white-paint mask (restricted to a road-shaped ROI).
2. Finds the nearest white line on the left and on the right of the image
   centre (Canny + Hough, clustered per physical line, then robust line fit).
3. Walks along each fitted line and measures where paint exists, which gives
   the dashes (runs) and tells solid from dashed.
4. Builds the trapezium:
      * bottom edge  : y of the NEAREST paint start (lowest paint pixel)
      * top edge     : y where the N-th dash (default 2nd) ends
      * both edges are horizontal in the image -> exactly parallel
      * sides lie exactly on the INNER edge of the paint (facing the lane)
5. Warps the trapezium to a rectangle.

If one side has no marking, the missing boundary is mirrored about the
image centre line (valid because the camera is in the lane centre).

Usage
-----
    python lane_homography.py road.jpg --out_dir results
    python lane_homography.py road.jpg --dash_index 2 --inset 0.01 --debug
"""

import argparse
import os
import sys

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class Line:
    """Line stored as x = x0 + k * (y - y0)  (suitable for near-vertical lines)."""

    def __init__(self, x0, y0, k):
        self.x0, self.y0, self.k = float(x0), float(y0), float(k)

    def x_at(self, y):
        return self.x0 + self.k * (np.asarray(y, dtype=np.float64) - self.y0)

    def mirrored(self, cx):
        """Mirror about the vertical line x = cx."""
        return Line(2 * cx - self.x0, self.y0, -self.k)


def white_mask(img_bgr, contrast=35, s_max=60, v_min=90):
    """
    Binary mask of white paint.
    Uses LOCAL contrast (white top-hat) so faded / dusk-lit paint is found,
    plus low saturation (rejects vegetation, sky tint) and a minimum brightness.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    ksz = int(0.05 * w) | 1                      # odd, wider than the nearest paint stripe
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = ((tophat >= contrast) & (hsv[..., 1] <= s_max) & (gray >= v_min))
    mask = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    # keep only elongated, reasonably sized blobs (paint stripes), drop speckle
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    min_long = max(15, int(0.02 * h))
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 60:
            continue
        ys, xs = np.where(labels[stats[i, cv2.CC_STAT_TOP]:stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT],
                                 stats[i, cv2.CC_STAT_LEFT]:stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]] == i)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(min(rw, rh), 1.0)
        if long_s >= min_long and long_s / short_s >= 2.5:
            keep[i] = True
    return (keep[labels].astype(np.uint8)) * 255


def road_roi(shape, roi_top_frac, half_width_frac=1.6):
    """Wide triangle/trapezoid below the horizon estimate; removes sky etc."""
    h, w = shape[:2]
    y_top = int(h * roi_top_frac)
    cx = w / 2.0
    half_top = 0.30 * w
    half_bot = half_width_frac * w / 2.0
    poly = np.array(
        [
            [cx - half_top, y_top],
            [cx + half_top, y_top],
            [cx + half_bot, h - 1],
            [cx - half_bot, h - 1],
        ],
        dtype=np.int32,
    )
    roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi, [poly], 255)
    return roi, y_top


def segment_params(seg, y_ref):
    """For a segment (x1,y1,x2,y2) return (x at y_ref, dx/dy, length)."""
    x1, y1, x2, y2 = seg
    dy = y2 - y1
    if abs(dy) < 1e-6:
        return None
    k = (x2 - x1) / dy
    x_ref = x1 + k * (y_ref - y1)
    length = float(np.hypot(x2 - x1, y2 - y1))
    return x_ref, k, length


def find_boundary(segments, side, cx, y_ref, w, min_total_len, min_abs_k=0.15, max_abs_k=6.0):
    """
    Pick the nearest physical line on `side` ('left'/'right') of cx.
    Segments are clustered by (x at y_ref, slope); the nearest cluster with
    enough total length wins. Returns a fitted Line or None.
    """
    cands = []
    for seg in segments:
        p = segment_params(seg, y_ref)
        if p is None:
            continue
        x_ref, k, length = p
        if not (min_abs_k <= abs(k) <= max_abs_k):
            continue
        # left line leans right as it goes up (dx/dy < 0); right line opposite
        if side == "left" and not (k < 0 and x_ref < cx):
            continue
        if side == "right" and not (k > 0 and x_ref > cx):
            continue
        cands.append((x_ref, k, length, seg))
    if not cands:
        return None

    # cluster along x_ref
    cands.sort(key=lambda c: c[0])
    tol_x = 0.035 * w
    tol_k = 0.25
    clusters = []
    for c in cands:
        placed = False
        for cl in clusters:
            mean_x = np.average([m[0] for m in cl], weights=[m[2] for m in cl])
            mean_k = np.average([m[1] for m in cl], weights=[m[2] for m in cl])
            if abs(c[0] - mean_x) < tol_x and abs(c[1] - mean_k) < tol_k:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    good = []
    for cl in clusters:
        total = sum(m[2] for m in cl)
        if total < min_total_len:
            continue
        mean_x = np.average([m[0] for m in cl], weights=[m[2] for m in cl])
        good.append((abs(mean_x - cx), cl))
    if not good:
        return None
    good.sort(key=lambda g: g[0])
    cl = good[0][1]

    pts = []
    for m in cl:
        x1, y1, x2, y2 = m[3]
        pts += [[x1, y1], [x2, y2]]
    pts = np.array(pts, dtype=np.float32)
    if len(pts) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    if abs(vy) < 1e-6:
        return None
    return Line(x0, y0, vx / vy)


def paint_runs(line, mask, y_top, y_bot, tol, min_gap=3, min_len=4):
    """
    Walk down the fitted line; return paint runs as (y_start_top, y_end_bottom)
    ordered from the NEAREST (bottom of image) to the farthest.
    """
    h, w = mask.shape
    y_bot = min(int(y_bot), h - 1)
    y_top = max(int(y_top), 0)
    ys = np.arange(y_top, y_bot + 1)
    xs = np.rint(line.x_at(ys)).astype(int)
    cov = np.zeros(len(ys), bool)
    for i, (y, x) in enumerate(zip(ys, xs)):
        x0, x1 = max(x - tol, 0), min(x + tol + 1, w)
        if x1 <= x0:
            continue
        cov[i] = mask[y, x0:x1].any()

    # raw runs
    runs = []
    start = None
    for i, c in enumerate(cov):
        if c and start is None:
            start = i
        if (not c) and start is not None:
            runs.append([start, i - 1])
            start = None
    if start is not None:
        runs.append([start, len(cov) - 1])
    if not runs:
        return []

    # merge tiny gaps
    merged = [runs[0]]
    for r in runs[1:]:
        if r[0] - merged[-1][1] - 1 <= min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if (r[1] - r[0] + 1) >= min_len]

    out = [(int(ys[r[0]]), int(ys[r[1]])) for r in merged]  # (top_y, bottom_y)
    out.sort(key=lambda r: -r[1])  # nearest first
    return out


def refine_inner_edge(line, mask, side, y_top, y_bot, step=3):
    """
    Re-fit a lane boundary to the INNER edge of the paint (the edge facing
    the lane centre): right edge of the left line, left edge of the right line.
    For each image row near the rough line, find the paint stripe, record its
    inner-edge x, then robustly fit x = k*y + b through those points.
    Returns a Line, or None if too few reliable rows (caller keeps rough line).
    """
    h, w = mask.shape
    win = max(15, int(0.04 * w))        # search half-width around the rough line
    max_run = int(0.05 * w)             # wider than this is not a lane stripe
    pts = []
    for y in range(max(int(y_top), 0), min(int(y_bot), h - 1) + 1, step):
        xc = int(round(float(line.x_at(y))))
        x0, x1 = max(xc - win, 0), min(xc + win + 1, w)
        if x1 - x0 < 3:
            continue
        row = mask[y, x0:x1] > 0
        idx = np.flatnonzero(row)
        if idx.size == 0:
            continue
        j = idx[np.argmin(np.abs(idx - (xc - x0)))]
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1)
        run = next(r for r in runs if r[0] <= j <= r[-1])
        # run cut by the search window (not the image border) -> unreliable
        if (run[0] == 0 and x0 > 0) or (run[-1] == len(row) - 1 and x1 < w):
            continue
        if run[-1] - run[0] + 1 > max_run:
            continue
        xe = x0 + run[-1] + 1.0 if side == "left" else x0 + run[0]
        pts.append((xe, y))
    if len(pts) < 8:
        return None
    pts = np.array(pts, dtype=np.float64)
    keep = np.ones(len(pts), bool)
    k = b = None
    for _ in range(4):
        if keep.sum() < 8:
            break
        k, b = np.polyfit(pts[keep, 1], pts[keep, 0], 1)
        res = np.abs(pts[:, 0] - (k * pts[:, 1] + b))
        thr = max(1.5, 3.0 * 1.4826 * np.median(res[keep]))
        new_keep = res <= thr
        if new_keep.sum() < 8 or (new_keep == keep).all():
            break
        keep = new_keep
    if k is None:
        return None
    return Line(b, 0.0, k)


def classify(runs, span_px, solid_frac=0.5):
    """
    'solid' if the NEAREST paint run is long (covers >= solid_frac of the
    visible road span), regardless of tiny stray runs beyond it (mask holes).
    A genuine dash is much shorter than that. 'none' if no paint at all.
    """
    if not runs:
        return "none"
    if (runs[0][1] - runs[0][0]) >= solid_frac * span_px:
        return "solid"
    return "dashed"


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def lane_homography(
    img,
    dash_index=2,
    inset=0.0,
    out_w=300,
    out_h=900,
    roi_top_frac=0.25,
    contrast=35,
    s_max=60,
    v_min=90,
    debug=False,
    max_asym=1.8,
):
    h, w = img.shape[:2]
    cx = w / 2.0

    mask_all = white_mask(img, contrast, s_max, v_min)
    roi, y_roi_top = road_roi(img.shape, roi_top_frac)
    mask = cv2.bitwise_and(mask_all, roi)

    edges = cv2.Canny(mask, 50, 150)
    segs = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=25,
        minLineLength=int(0.03 * h), maxLineGap=int(0.02 * h),
    )
    if segs is None:
        raise RuntimeError("No line segments found. Adjust --v_min / --roi_top.")
    segs = np.asarray(segs).reshape(-1, 4).astype(np.float64)

    min_total = 0.06 * h
    left = find_boundary(segs, "left", cx, h - 1, w, min_total)
    right = find_boundary(segs, "right", cx, h - 1, w, min_total)
    if left is None and right is None:
        raise RuntimeError("Could not detect any lane line on either side.")

    # sanity: a boundary far wider than the other side is probably the
    # neighbouring lane's line (own-lane marking absent) -> drop and mirror
    if left is not None and right is not None:
        dl = cx - float(left.x_at(h - 1))
        dr = float(right.x_at(h - 1)) - cx
        if dl > max_asym * dr:
            left = None
        elif dr > max_asym * dl:
            right = None

    # paint analysis on detected sides
    tol = max(4, int(0.008 * w))
    span = (h - 1) - y_roi_top
    info = {}
    for name, ln in (("left", left), ("right", right)):
        if ln is None:
            info[name] = {"type": "none", "runs": []}
            continue
        runs = paint_runs(ln, mask, y_roi_top, h - 1, tol)
        info[name] = {"type": classify(runs, span), "runs": runs}

    # geometry lines: re-fit to the inner paint edge (fallback: rough line)
    geo = {}
    for name, ln in (("left", left), ("right", right)):
        if ln is None:
            geo[name] = None
            continue
        ref = refine_inner_edge(ln, mask, name, y_roi_top, h - 1)
        if ref is None:
            print(f"WARNING: could not refine {name} edge; using rough line.", file=sys.stderr)
        geo[name] = ref if ref is not None else ln
    left, right = geo["left"], geo["right"]

    # mirror missing side
    mirrored_side = None
    if left is None:
        left, mirrored_side = right.mirrored(cx), "left"
    if right is None:
        right, mirrored_side = left.mirrored(cx), "right"

    # ---- bottom y: nearest paint start ------------------------------------
    # A solid line just runs off the image edge, so its "start" is not a real
    # start. Prefer the nearest dash start; only use solid lines if no dashes.
    dashed_bottoms = [info[s]["runs"][0][1] for s in ("left", "right")
                      if info[s]["type"] == "dashed" and info[s]["runs"]]
    any_bottoms = [info[s]["runs"][0][1] for s in ("left", "right") if info[s]["runs"]]
    if not any_bottoms:
        raise RuntimeError("Lines found but no paint along them; check thresholds.")
    y_bot = int(max(dashed_bottoms) if dashed_bottoms else max(any_bottoms))

    # ---- top y: end of N-th dash on dashed sides --------------------------
    tops = []
    for s in ("left", "right"):
        if info[s]["type"] == "dashed":
            runs = info[s]["runs"]
            idx = min(dash_index, len(runs)) - 1
            tops.append(runs[idx][0])
    if tops:
        y_top = int(round(np.mean(tops)))
    else:
        # both solid (or single visible run): use end of visible paint
        ends = [info[s]["runs"][0][0] for s in ("left", "right") if info[s]["runs"]]
        y_top = int(min(ends))
        print("WARNING: no dashed side found; top edge = end of visible solid line.",
              file=sys.stderr)

    if y_bot - y_top < 10:
        raise RuntimeError(f"Degenerate trapezium (y_top={y_top}, y_bot={y_bot}).")

    # ---- trapezium corners (inset inside the lane) ------------------------
    def edge_x(y):
        xl, xr = float(left.x_at(y)), float(right.x_at(y))
        if xr <= xl:
            raise RuntimeError("Left/right lines cross; detection failed.")
        d = inset * (xr - xl)
        return xl + d, xr - d

    xl_t, xr_t = edge_x(y_top)
    xl_b, xr_b = edge_x(y_bot)
    src = np.float32([[xl_t, y_top], [xr_t, y_top], [xr_b, y_bot], [xl_b, y_bot]])
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])

    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_LINEAR)

    result = {
        "H": H, "src": src, "warped": warped,
        "info": info, "mirrored_side": mirrored_side,
        "y_top": y_top, "y_bot": y_bot,
    }

    if debug:
        dbg = img.copy()
        for ln, col in ((left, (255, 0, 0)), (right, (0, 0, 255))):
            cv2.line(dbg, (int(ln.x_at(y_roi_top)), y_roi_top),
                     (int(ln.x_at(h - 1)), h - 1), col, 1)
        cv2.polylines(dbg, [src.astype(np.int32)], True, (0, 255, 0), 2)
        for p in src:
            cv2.circle(dbg, tuple(int(v) for v in p), 6, (0, 255, 255), -1)
        result["debug"] = dbg
        result["mask"] = mask
    return result


def main():
    ap = argparse.ArgumentParser(description="Lane-only homography (bird's-eye view).")
    ap.add_argument("image")
    ap.add_argument("--out_dir", default="homography_out")
    ap.add_argument("--dash_index", type=int, default=2, help="top edge = end of this dash (default 2)")
    ap.add_argument("--inset", type=float, default=0.0, help="extra margin (fraction of lane width) inside the paint edge; 0 = exactly on it")
    ap.add_argument("--out_w", type=int, default=300)
    ap.add_argument("--out_h", type=int, default=900)
    ap.add_argument("--roi_top", type=float, default=0.25, help="horizon row as fraction of image height")
    ap.add_argument("--contrast", type=int, default=35, help="min paint-vs-road brightness difference")
    ap.add_argument("--v_min", type=int, default=90, help="min absolute brightness of paint")
    ap.add_argument("--s_max", type=int, default=60, help="max saturation for white paint")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Cannot read image: {a.image}")

    res = lane_homography(
        img, a.dash_index, a.inset, a.out_w, a.out_h,
        a.roi_top, a.contrast, a.s_max, a.v_min, a.debug,
    )

    os.makedirs(a.out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(a.out_dir, "birdseye.png"), res["warped"])
    if a.debug:
        cv2.imwrite(os.path.join(a.out_dir, "debug_overlay.png"), res["debug"])
        cv2.imwrite(os.path.join(a.out_dir, "debug_mask.png"), res["mask"])
    np.save(os.path.join(a.out_dir, "H.npy"), res["H"])

    print("Left line :", res["info"]["left"]["type"])
    print("Right line:", res["info"]["right"]["type"])
    if res["mirrored_side"]:
        print(f"Note: {res['mirrored_side']} boundary was missing -> mirrored from the other side.")
    print(f"y_bottom = {res['y_bot']}, y_top = {res['y_top']}")
    print("Trapezium (TL, TR, BR, BL):\n", res["src"])
    print("Saved to", a.out_dir)


if __name__ == "__main__":
    main()
