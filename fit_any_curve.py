import numpy as np
from PIL import Image
from collections import deque

from skimage.morphology import skeletonize
from skimage.measure import label
from skimage.draw import line
from scipy.interpolate import splprep, splev


# =========================================================
# 1. 경로 설정
# =========================================================
INPUT_PATH = "curve_sym.png"         # <- 네 이미지 파일 경로로 바꿔
OUTPUT_PATH = "curve_smooth_320.png"   # 결과 저장 경로

TARGET_H = 320
TARGET_W = 320

THRESHOLD = 127
DENSE = 1500        # spline 샘플 개수
SMOOTH_S = 5.0      # 클수록 더 부드러움
DO_THIN = True


# =========================================================
# 2. 유틸
# =========================================================
def neighbors8(y, x, H, W):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                yield ny, nx


def keep_largest_cc(mask):
    lab = label(mask, connectivity=2)
    if lab.max() == 0:
        return mask

    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == counts.argmax()


def build_graph_from_mask(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([ys, xs], axis=1).astype(np.int32)   # (y, x)

    index = {(int(y), int(x)): i for i, (y, x) in enumerate(pts.tolist())}
    adj = [[] for _ in range(len(pts))]

    H, W = mask.shape
    for i, (y, x) in enumerate(pts.tolist()):
        for ny, nx in neighbors8(y, x, H, W):
            j = index.get((ny, nx))
            if j is not None:
                adj[i].append(j)

    return pts, adj


def bfs_farthest(adj, start):
    n = len(adj)
    dist = -np.ones(n, dtype=np.int32)
    parent = -np.ones(n, dtype=np.int32)

    q = deque([start])
    dist[start] = 0

    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)

    farthest = int(np.argmax(dist))
    return farthest, parent, dist


def reconstruct_path(parent, start, end):
    path = [end]
    cur = end

    while cur != start and cur >= 0:
        cur = int(parent[cur])
        if cur < 0:
            break
        path.append(cur)

    path.reverse()
    return path


def extract_main_path(mask):
    pts, adj = build_graph_from_mask(mask)

    if len(pts) == 0:
        raise ValueError("No foreground pixels found.")

    if len(pts) == 1:
        return pts.astype(np.float32)

    u, _, _ = bfs_farthest(adj, 0)
    v, parent, _ = bfs_farthest(adj, u)
    path_idx = reconstruct_path(parent, u, v)

    return pts[path_idx].astype(np.float32)   # (N, 2), (y, x)


def arc_length_parameterize(pts_yx):
    diff = pts_yx[1:] - pts_yx[:-1]
    seg = np.sqrt((diff ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(seg)])

    if s[-1] <= 1e-8:
        return np.linspace(0.0, 1.0, len(pts_yx), dtype=np.float64)

    return (s / s[-1]).astype(np.float64)


def fit_spline(pts_yx, smooth_s=5.0, dense=1500):
    """
    pts_yx: (N,2), order=(y,x)
    return: fitted points, shape (dense,2), order=(y,x)
    """
    if len(pts_yx) < 4:
        return pts_yx.copy()

    y = pts_yx[:, 0].astype(np.float64)
    x = pts_yx[:, 1].astype(np.float64)

    u = arc_length_parameterize(pts_yx)

    k = min(3, len(pts_yx) - 1)
    tck, _ = splprep([x, y], u=u, s=smooth_s, k=k)

    u_new = np.linspace(0.0, 1.0, dense, dtype=np.float64)
    x_new, y_new = splev(u_new, tck)

    return np.stack([y_new, x_new], axis=1).astype(np.float32)


def scale_points_yx(pts_yx, src_hw, dst_hw):
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw

    pts_yx = np.asarray(pts_yx, dtype=np.float32)

    y = pts_yx[:, 0]
    x = pts_yx[:, 1]

    if src_h <= 1 or src_w <= 1:
        return pts_yx.copy()

    y_new = y / (src_h - 1) * (dst_h - 1)
    x_new = x / (src_w - 1) * (dst_w - 1)

    return np.stack([y_new, x_new], axis=1).astype(np.float32)


def rasterize_polyline_yx(pts_yx, shape_hw, do_thin=True):
    H, W = shape_hw
    out = np.zeros((H, W), dtype=np.uint8)

    if len(pts_yx) == 0:
        return out

    if len(pts_yx) == 1:
        y0 = int(round(pts_yx[0, 0]))
        x0 = int(round(pts_yx[0, 1]))
        if 0 <= y0 < H and 0 <= x0 < W:
            out[y0, x0] = 1
        return (skeletonize(out > 0).astype(np.uint8) * 255) if do_thin else (out * 255)

    for p0, p1 in zip(pts_yx[:-1], pts_yx[1:]):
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
# 3. 실행
# =========================================================
img = Image.open(INPUT_PATH).convert("L")
arr = np.array(img)

mask = arr > THRESHOLD
mask = keep_largest_cc(mask)
mask = skeletonize(mask)

main_path = extract_main_path(mask)                  # (N,2), (y,x)
smooth_path = fit_spline(main_path, smooth_s=SMOOTH_S, dense=DENSE)
smooth_path_320 = scale_points_yx(
    smooth_path,
    src_hw=mask.shape,
    dst_hw=(TARGET_H, TARGET_W),
)

out_img = rasterize_polyline_yx(
    smooth_path_320,
    shape_hw=(TARGET_H, TARGET_W),
    do_thin=DO_THIN,
)

Image.fromarray(out_img, mode="L").save(OUTPUT_PATH)

print("Done.")
print("Input :", INPUT_PATH)
print("Output:", OUTPUT_PATH)
print("Original size:", mask.shape)
print("Target size  :", (TARGET_H, TARGET_W))