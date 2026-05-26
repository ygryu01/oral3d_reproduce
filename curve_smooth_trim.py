from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image
from skimage.draw import line
from skimage.morphology import skeletonize


# =========================================================
# Settings
# =========================================================
INPUT_PATH = Path("/home/alphayoung8/log1/oral3d_reproduce/curve_smooth_320.png")
OUTPUT_PATH = Path("/home/alphayoung8/log1/oral3d_reproduce/curve_smooth_320_trimmed.png")

THRESHOLD = 127

# 양 끝에서 자를 길이. 단위는 pixel.
# 너무 많이 자르면 arch가 짧아지므로 10~40 정도부터 확인.
TRIM_START = 30
TRIM_END = 30

DO_THIN = True


# =========================================================
# 8-neighbor utilities
# =========================================================
def neighbors8(y, x, H, W):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue

            ny, nx = y + dy, x + dx

            if 0 <= ny < H and 0 <= nx < W:
                yield ny, nx


def bfs_farthest(mask, start):
    H, W = mask.shape

    q = deque([start])
    dist = {start: 0}
    parent = {start: None}

    while q:
        y, x = q.popleft()

        for ny, nx in neighbors8(y, x, H, W):
            if mask[ny, nx] and (ny, nx) not in dist:
                dist[(ny, nx)] = dist[(y, x)] + 1
                parent[(ny, nx)] = (y, x)
                q.append((ny, nx))

    farthest = max(dist, key=dist.get)

    return farthest, parent


def extract_main_path(mask):
    """
    1-pixel curve mask에서 가장 긴 path를 추출하고 순서대로 반환합니다.

    return:
        pts_yx: (N, 2), order = (y, x)
    """
    ys, xs = np.nonzero(mask)

    if len(ys) == 0:
        raise ValueError("No foreground pixels found.")

    start = (int(ys[0]), int(xs[0]))

    a, _ = bfs_farthest(mask, start)
    b, parent = bfs_farthest(mask, a)

    path = []
    cur = b

    while cur is not None:
        path.append(cur)
        cur = parent[cur]

    path.reverse()

    return np.array(path, dtype=np.float32)


def trim_polyline_by_arclength(pts_yx, trim_start=25, trim_end=25):
    """
    pts_yx의 양 끝에서 arc length 기준으로 trim합니다.
    """
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) < 2:
        return pts

    diff = pts[1:] - pts[:-1]
    seg = np.sqrt((diff ** 2).sum(axis=1))

    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])

    if total <= 1e-6:
        return pts

    start_s = float(trim_start)
    end_s = total - float(trim_end)

    if start_s >= end_s:
        raise ValueError(
            f"Trim is too large. total_length={total:.2f}, "
            f"trim_start={trim_start}, trim_end={trim_end}"
        )

    keep = (s >= start_s) & (s <= end_s)
    pts_trim = pts[keep]

    # 경계가 너무 거칠어지는 것을 줄이기 위해 start/end 위치를 보간해서 추가
    y_start = np.interp(start_s, s, pts[:, 0])
    x_start = np.interp(start_s, s, pts[:, 1])
    y_end = np.interp(end_s, s, pts[:, 0])
    x_end = np.interp(end_s, s, pts[:, 1])

    pts_trim = np.vstack([
        np.array([[y_start, x_start]], dtype=np.float32),
        pts_trim,
        np.array([[y_end, x_end]], dtype=np.float32),
    ])

    return pts_trim.astype(np.float32)


def rasterize_polyline_yx(pts_yx, shape_hw, do_thin=True):
    H, W = shape_hw

    out = np.zeros((H, W), dtype=np.uint8)
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) == 0:
        return out

    if len(pts) == 1:
        y, x = pts[0]
        yi = int(round(y))
        xi = int(round(x))

        if 0 <= yi < H and 0 <= xi < W:
            out[yi, xi] = 1

        return out * 255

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
        out = skeletonize(out > 0).astype(np.uint8)

    return out * 255


# =========================================================
# Run
# =========================================================
img = Image.open(INPUT_PATH).convert("L")
arr = np.asarray(img)

mask = arr > THRESHOLD
mask = skeletonize(mask)

pts = extract_main_path(mask)

pts_trim = trim_polyline_by_arclength(
    pts,
    trim_start=TRIM_START,
    trim_end=TRIM_END,
)

out = rasterize_polyline_yx(
    pts_trim,
    shape_hw=mask.shape,
    do_thin=DO_THIN,
)

Image.fromarray(out, mode="L").save(OUTPUT_PATH)

print("Done.")
print(f"Input : {INPUT_PATH}")
print(f"Output: {OUTPUT_PATH}")
print(f"Original points: {len(pts)}")
print(f"Trimmed points : {len(pts_trim)}")
print(f"Trim start/end : {TRIM_START}, {TRIM_END}")