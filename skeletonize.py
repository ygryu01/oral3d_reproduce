import re
from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image

from skimage.morphology import (
    disk,
    binary_closing,
    binary_opening,
    remove_small_holes,
    remove_small_objects,
    skeletonize,
)
from skimage.draw import line
from skimage.measure import label
from scipy.fft import dct, idct


# =========================================================
# 1. Mask preprocessing
# =========================================================
def clean_mask(mask, close_r=3, open_r=2, hole_area=128, obj_size=128):
    mask = mask.astype(bool)

    mask = remove_small_holes(mask, area_threshold=hole_area)
    mask = remove_small_objects(mask, min_size=obj_size)

    if close_r > 0:
        mask = binary_closing(mask, disk(close_r))

    if open_r > 0:
        mask = binary_opening(mask, disk(open_r))

    return mask


def keep_largest_cc(bw):
    bw = bw.astype(bool)
    lab = label(bw, connectivity=2)

    if lab.max() == 0:
        return bw

    counts = np.bincount(lab.ravel())
    counts[0] = 0

    return lab == counts.argmax()


# =========================================================
# 2. Skeleton main path extraction
# =========================================================
def neighbors8(y, x, H, W):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue

            ny, nx = y + dy, x + dx

            if 0 <= ny < H and 0 <= nx < W:
                yield ny, nx


def bfs_farthest(skel, start):
    H, W = skel.shape

    q = deque([start])
    dist = {start: 0}
    parent = {start: None}

    while q:
        y, x = q.popleft()

        for ny, nx in neighbors8(y, x, H, W):
            if skel[ny, nx] and (ny, nx) not in dist:
                dist[(ny, nx)] = dist[(y, x)] + 1
                parent[(ny, nx)] = (y, x)
                q.append((ny, nx))

    farthest = max(dist, key=dist.get)

    return farthest, dist, parent


def skeleton_main_path(skel):
    skel = skel.astype(bool)

    ys, xs = np.where(skel)
    if len(ys) == 0:
        return skel

    H, W = skel.shape

    degree = np.zeros_like(skel, dtype=np.uint8)

    for y, x in zip(ys, xs):
        cnt = 0
        for ny, nx in neighbors8(y, x, H, W):
            if skel[ny, nx]:
                cnt += 1
        degree[y, x] = cnt

    endpoints = list(zip(*np.where(skel & (degree == 1))))

    if len(endpoints) > 0:
        start = endpoints[0]
    else:
        start = (ys[0], xs[0])

    a, _, _ = bfs_farthest(skel, start)
    b, _, parent = bfs_farthest(skel, a)

    path = np.zeros_like(skel, dtype=bool)

    cur = b
    while cur is not None:
        path[cur] = True
        cur = parent[cur]

    return path


# =========================================================
# 3. Ordered path points
# =========================================================
def ordered_points_from_single_path(path_bool):
    path = path_bool.astype(bool)

    ys, xs = np.where(path)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    H, W = path.shape

    degree = {}
    for y, x in zip(ys, xs):
        cnt = 0
        for ny, nx in neighbors8(y, x, H, W):
            if path[ny, nx]:
                cnt += 1
        degree[(y, x)] = cnt

    endpoints = [p for p, d in degree.items() if d == 1]

    if len(endpoints) > 0:
        start = endpoints[0]
    else:
        start = (ys[0], xs[0])

    pts = [start]
    prev = None
    cur = start

    visited = {start}

    while True:
        nbrs = [
            q for q in neighbors8(cur[0], cur[1], H, W)
            if path[q] and q != prev
        ]

        nbrs = [q for q in nbrs if q not in visited]

        if len(nbrs) == 0:
            break

        nxt = nbrs[0]

        pts.append(nxt)
        visited.add(nxt)

        prev, cur = cur, nxt

    return np.array(pts, dtype=np.float32)  # y, x


# =========================================================
# 4. Arc-length resampling
# =========================================================
def resample_polyline_arclength(pts_yx, n_samples=600):
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) == 0:
        return pts

    if len(pts) == 1:
        return np.repeat(pts, n_samples, axis=0)

    diff = pts[1:] - pts[:-1]
    seg_len = np.sqrt((diff ** 2).sum(axis=1))

    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = s[-1]

    if total_len <= 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)

    t = np.linspace(0.0, total_len, n_samples, dtype=np.float32)

    y = np.interp(t, s, pts[:, 0]).astype(np.float32)
    x = np.interp(t, s, pts[:, 1]).astype(np.float32)

    return np.stack([y, x], axis=1)


# =========================================================
# 5. DCT smoothing
# =========================================================
def smooth_curve_dct(pts_yx, keep=12):
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) == 0:
        return pts

    def lowpass(sig, keep):
        C = dct(sig, type=2, norm="ortho")

        Cf = np.zeros_like(C)
        k = int(min(max(1, keep), len(C)))

        Cf[:k] = C[:k]

        return idct(Cf, type=2, norm="ortho")

    y = lowpass(pts[:, 0], keep)
    x = lowpass(pts[:, 1], keep)

    return np.stack([y.astype(np.float32), x.astype(np.float32)], axis=1)


# =========================================================
# 6. Rasterize smoothed curve to 1-pixel mask
# =========================================================
def rasterize_polyline_to_1px(pts_yx, shape_hw, do_thin=True):
    H, W = shape_hw

    pts = np.asarray(pts_yx, dtype=np.float32)
    out = np.zeros((H, W), dtype=np.uint8)

    if len(pts) == 0:
        return out.astype(bool)

    if len(pts) == 1:
        y0 = int(round(pts[0, 0]))
        x0 = int(round(pts[0, 1]))

        if 0 <= y0 < H and 0 <= x0 < W:
            out[y0, x0] = 1

        return skeletonize(out.astype(bool)) if do_thin else out.astype(bool)

    for p0, p1 in zip(pts[:-1], pts[1:]):
        y0, x0 = p0
        y1, x1 = p1

        rr, cc = line(
            int(round(y0)),
            int(round(x0)),
            int(round(y1)),
            int(round(x1)),
        )

        rr = np.clip(rr, 0, H - 1)
        cc = np.clip(cc, 0, W - 1)

        out[rr, cc] = 1

    if do_thin:
        return skeletonize(out.astype(bool))

    return out.astype(bool)


def smooth_centerline_from_path(path_bool, n_samples=600, keep=12, do_thin=True):
    pts = ordered_points_from_single_path(path_bool)
    pts_u = resample_polyline_arclength(pts, n_samples=n_samples)
    pts_s = smooth_curve_dct(pts_u, keep=keep)
    smooth_mask = rasterize_polyline_to_1px(
        pts_s,
        path_bool.shape,
        do_thin=do_thin,
    )

    return pts_u, pts_s, smooth_mask


# =========================================================
# 7. Batch processing
# =========================================================
INPUT_DIR = Path("/home/alphayoung8/log1/nebla/axial_mip_pred")
OUTPUT_DIR = Path("/home/alphayoung8/log1/nebla/axial_skeleton_pred")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pattern = re.compile(r"mask_axial_(.+)\.png$", re.IGNORECASE)
files = sorted(INPUT_DIR.glob("mask_axial_*.png"))

subject_codes = []

for p in files:
    m = pattern.search(p.name)
    if m:
        subject_codes.append(m.group(1))

subject_codes = sorted(set(subject_codes))

if len(subject_codes) == 0:
    raise FileNotFoundError(
        f"No files like mask_axial_{{subject_code}}.png found in: {INPUT_DIR}"
    )

print(f"Found {len(subject_codes)} subjects from {INPUT_DIR}")


# =========================================================
# 8. Parameters
# =========================================================
CLOSE_R = 3
OPEN_R = 2
HOLE_AREA = 128
OBJ_SIZE = 128

N_SAMPLES = 600
KEEP = 12
DO_THIN = True

saved = 0
skipped = 0


for i, subject_code in enumerate(subject_codes, 1):
    in_path = INPUT_DIR / f"mask_axial_{subject_code}.png"
    out_path = OUTPUT_DIR / f"skeleton_axial_{subject_code}.png"

    try:
        img = Image.open(in_path).convert("L")
        arr = np.array(img)

        # Segmentation 결과가 0/255 binary라면 >127이 안전합니다.
        mask = arr > 127

        if mask.sum() == 0:
            print(f"[skip] {subject_code}: empty mask")
            skipped += 1
            continue

        # 1) clean mask
        mask_clean = clean_mask(
            mask,
            close_r=CLOSE_R,
            open_r=OPEN_R,
            hole_area=HOLE_AREA,
            obj_size=OBJ_SIZE,
        )

        mask_clean = keep_largest_cc(mask_clean)

        if mask_clean.sum() == 0:
            print(f"[skip] {subject_code}: empty mask after cleaning")
            skipped += 1
            continue

        # 2) skeletonize
        skel = skeletonize(mask_clean)
        skel = keep_largest_cc(skel)

        if skel.sum() == 0:
            print(f"[skip] {subject_code}: empty skeleton")
            skipped += 1
            continue

        # 3) extract main path
        path = skeleton_main_path(skel)

        if path.sum() == 0:
            print(f"[skip] {subject_code}: empty main path")
            skipped += 1
            continue

        # 4) smooth centerline
        _, _, smooth_mask = smooth_centerline_from_path(
            path,
            n_samples=N_SAMPLES,
            keep=KEEP,
            do_thin=DO_THIN,
        )

        # 5) save
        out_img = (smooth_mask.astype(np.uint8) * 255)
        Image.fromarray(out_img).save(out_path)

        saved += 1

        if i % 25 == 0 or i == len(subject_codes):
            print(
                f"[progress] {i}/{len(subject_codes)} | "
                f"saved={saved} skipped={skipped}"
            )

    except Exception as e:
        print(f"[skip] {subject_code}: error = {e}")
        skipped += 1
        continue


print(f"Done. saved={saved}, skipped={skipped}")
print(f"Output directory: {OUTPUT_DIR}")