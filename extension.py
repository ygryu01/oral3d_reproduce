import re
from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image
from skimage.draw import line
from skimage.morphology import skeletonize


# =========================================================
# 1. 8-neighbor utilities
# =========================================================
def neighbors8(y, x, H, W):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue

            ny, nx = y + dy, x + dx

            if 0 <= ny < H and 0 <= nx < W:
                yield ny, nx


# =========================================================
# 2. Longest skeleton path extraction
# =========================================================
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

    return farthest, parent


def skeleton_path(skel_bool):
    skel = skel_bool.astype(bool)

    ys, xs = np.where(skel)

    if len(ys) == 0:
        return skel

    start = (int(ys[0]), int(xs[0]))

    a, _ = bfs_farthest(skel, start)
    b, parent = bfs_farthest(skel, a)

    path = np.zeros_like(skel, dtype=bool)

    cur = b
    while cur is not None:
        path[cur] = True
        cur = parent[cur]

    return path


# =========================================================
# 3. Order points along the skeleton path
# =========================================================
def ordered_points(path_bool):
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

        degree[(int(y), int(x))] = cnt

    endpoints = [p for p, d in degree.items() if d == 1]

    if len(endpoints) > 0:
        start = endpoints[0]
    else:
        start = (int(ys[0]), int(xs[0]))

    pts = [start]
    prev = None
    cur = start
    visited = {start}

    while True:
        nbrs = [
            q for q in neighbors8(cur[0], cur[1], H, W)
            if path[q] and q != prev and q not in visited
        ]

        if len(nbrs) == 0:
            break

        nxt = nbrs[0]

        pts.append(nxt)
        visited.add(nxt)

        prev, cur = cur, nxt

    return np.array(pts, dtype=np.float32)  # y, x


# =========================================================
# 4. Endpoint extension
# =========================================================
def estimate_tangent(pts_yx, at_start=True, k=15):
    pts = np.asarray(pts_yx, dtype=np.float32)
    N = len(pts)

    if N < 2:
        y0, x0 = pts[0]
        return (float(y0), float(x0)), 0.0, 1

    k = int(min(max(2, k), N))

    if at_start:
        y0, x0 = pts[0]
        vy = pts[0, 0] - pts[k - 1, 0]
        vx = pts[0, 1] - pts[k - 1, 1]
    else:
        y0, x0 = pts[-1]
        vy = pts[-1, 0] - pts[-k, 0]
        vx = pts[-1, 1] - pts[-k, 1]

    eps = 1e-6

    if abs(vx) < eps:
        vx = eps if vx >= 0 else -eps

    slope = float(vy / vx)
    sign_dx = 1 if vx > 0 else -1

    return (float(y0), float(x0)), slope, sign_dx


def extend_endpoint(
    pts_yx,
    at_start=True,
    ext_len=50,
    lam=30.0,
    k_tangent=15,
):
    """
    한쪽 endpoint를 부드럽게 연장합니다.

    이미지 좌표계:
        x: 오른쪽이 +
        y: 아래쪽이 +

    ext_len:
        연장 길이(pixel)

    lam:
        기울기 감쇠 scale.
        클수록 기존 tangent 방향을 오래 유지합니다.
    """
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    (y0, x0), m0, sign_dx = estimate_tangent(
        pts,
        at_start=at_start,
        k=k_tangent,
    )

    ext_len = int(max(1, ext_len))
    lam = float(max(1e-3, lam))

    s = np.arange(1, ext_len + 1, dtype=np.float32)

    x = x0 + sign_dx * s

    # dy/ds가 exponential decay하도록 연장
    # dx/ds = sign_dx 이므로 y 방향도 tangent 부호를 따라감
    y = y0 + sign_dx * m0 * lam * (1.0 - np.exp(-s / lam))

    return np.stack([y, x], axis=1).astype(np.float32)


def extend_ends(
    pts_yx,
    ext_len=50,
    lam=30.0,
    k_tangent=15,
):
    pts = np.asarray(pts_yx, dtype=np.float32)

    if len(pts) == 0:
        return pts

    ext_start = extend_endpoint(
        pts,
        at_start=True,
        ext_len=ext_len,
        lam=lam,
        k_tangent=k_tangent,
    )[::-1]

    ext_end = extend_endpoint(
        pts,
        at_start=False,
        ext_len=ext_len,
        lam=lam,
        k_tangent=k_tangent,
    )

    pts_ext = np.vstack([ext_start, pts, ext_end]).astype(np.float32)

    return pts_ext


# =========================================================
# 5. Rasterize polyline to 1-pixel mask
# =========================================================
def rasterize_polyline(pts_yx, shape_hw, do_thin=True):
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


# =========================================================
# 6. Batch run
# =========================================================
SKEL_DIR = Path("/home/alphayoung8/log1/nebla/axial_skeleton_pred")
OUT_DIR = Path("/home/alphayoung8/log1/nebla/axial_extension_pred")

OUT_DIR.mkdir(parents=True, exist_ok=True)

pattern = re.compile(r"skeleton_axial_(.+)\.png$", re.IGNORECASE)
skel_files = sorted(SKEL_DIR.glob("skeleton_axial_*.png"))

subject_codes = []

for p in skel_files:
    m = pattern.search(p.name)

    if m:
        subject_codes.append(m.group(1))

subject_codes = sorted(set(subject_codes))

if len(subject_codes) == 0:
    raise FileNotFoundError(
        f"No files like skeleton_axial_{{subject_code}}.png found in: {SKEL_DIR}"
    )

print(f"Found {len(subject_codes)} subjects from {SKEL_DIR}")


# =========================================================
# 7. Parameters for 320 x 320 skeleton images
# =========================================================
TARGET_H = 320
TARGET_W = 320

EXT_LEN = 26
LAM = 30.0
K_TAN = 15
DO_THIN = True

saved = 0
skipped = 0


for i, subject_code in enumerate(subject_codes, 1):
    in_path = SKEL_DIR / f"skeleton_axial_{subject_code}.png"
    out_path = OUT_DIR / f"extended_axial_{subject_code}.png"

    try:
        img = Image.open(in_path).convert("L")
        arr = np.array(img)

        H, W = arr.shape

        if (H, W) != (TARGET_H, TARGET_W):
            print(
                f"[warn] subject {subject_code}: image size is {(H, W)}, "
                f"expected {(TARGET_H, TARGET_W)}"
            )

        skel = arr > 127

        if skel.sum() == 0:
            print(f"[skip] subject {subject_code}: empty skeleton")
            skipped += 1
            continue

        skel = skeletonize(skel)

        path = skeleton_path(skel)

        if path.sum() == 0:
            print(f"[skip] subject {subject_code}: empty main path")
            skipped += 1
            continue

        pts = ordered_points(path)

        if len(pts) < 2:
            print(f"[skip] subject {subject_code}: too few points")
            skipped += 1
            continue

        pts_ext = extend_ends(
            pts,
            ext_len=EXT_LEN,
            lam=LAM,
            k_tangent=K_TAN,
        )

        mask_ext = rasterize_polyline(
            pts_ext,
            shape_hw=skel.shape,
            do_thin=DO_THIN,
        )

        out_img = (mask_ext.astype(np.uint8) * 255)
        Image.fromarray(out_img, mode="L").save(out_path)

        saved += 1

        if i % 25 == 0 or i == len(subject_codes):
            print(
                f"[progress] {i}/{len(subject_codes)} | "
                f"saved={saved} skipped={skipped}"
            )

    except Exception as e:
        print(f"[skip] subject {subject_code}: error = {e}")
        skipped += 1
        continue


print(f"Done. saved={saved}, skipped={skipped}")
print(f"Output directory: {OUT_DIR}")
print(f"Params: EXT_LEN={EXT_LEN}, LAM={LAM}, K_TAN={K_TAN}")