import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import ndimage as ndi
import csv
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from PIL import Image

nii_path = Path("/home/alphayoung8/log1/nebla/data/cbct_label/1.nii.gz")
out_dir = nii_path.parent / "mip_outputs"
out_dir.mkdir(exist_ok=True)

# ============================================================
# Parameters
# ============================================================
end_band_frac = 0.16
min_area = 50

n_points = 21
curve_half_width = 40.0
curve_height = 70.0
vertical_offset = 0.0

ray_samples = 240

# For interval i, rays are generated from the previous center-line
# orientation to the current final orientation. For i=0, use this many
# theta steps before the final line.
first_interval_steps = 8

# CBCT intensity volume used for SimPX-style line sampling
sampling_nii_path = Path("/home/alphayoung8/log1/nebla/data/cbct_nii/1.nii.gz")

# SimPX-style pixel formula
CLIP_LOW = -500.0
CLIP_HIGH = 2500.0
BONE_THR = 500.0
SIMPX_BETA_INIT = 1e-6
CLIP_MAX = 0.08
BETA_PERCENTILE = 99.5

# CUDA if available; CPU fallback for debugging
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1. Load volume and make axial MIP
# ============================================================
nii = nib.load(str(nii_path))
nii = nib.as_closest_canonical(nii)
vol = nii.get_fdata()

mip = np.max(vol, axis=2)
mip_mask = np.any(vol > 0, axis=2)

# display coordinates: x rightward, y downward
display_mip = np.flipud(mip.T)
mask = np.flipud(mip_mask.T).astype(bool)

H, W = mask.shape

# ============================================================
# 2. Clean foreground mask
# ============================================================
mask = ndi.binary_closing(mask, iterations=2)
mask = ndi.binary_opening(mask, iterations=1)

labeled, num = ndi.label(mask)
if num == 0:
    raise RuntimeError("No foreground component found.")

sizes = ndi.sum(mask, labeled, index=np.arange(1, num + 1))
clean = np.zeros_like(mask, dtype=bool)
for lab, area in enumerate(sizes, start=1):
    if area >= min_area:
        clean |= (labeled == lab)
mask = clean

ys, xs = np.where(mask)
if len(xs) == 0:
    raise RuntimeError("No valid foreground remains after cleaning.")

x_center_global = 0.5 * (xs.min() + xs.max())

# ============================================================
# 3. Find L-mid and R-mid
# ============================================================
def find_endpoint_midpoint(mask, side="left", end_band_frac=0.16, method="bbox"):
    yy, xx = np.indices(mask.shape)

    if side == "left":
        side_mask = mask & (xx < x_center_global)
    elif side == "right":
        side_mask = mask & (xx > x_center_global)
    else:
        raise ValueError("side must be 'left' or 'right'.")

    sy, sx = np.where(side_mask)
    if len(sx) == 0:
        raise RuntimeError(f"No foreground found on {side} side.")

    y_min = sy.min()
    y_max = sy.max()
    side_height = y_max - y_min + 1
    band = max(8, int(side_height * end_band_frac))
    terminal = side_mask & (yy >= y_max - band)

    tlabeled, tnum = ndi.label(terminal)
    if tnum == 0:
        raise RuntimeError(f"No terminal region found on {side} side.")

    best_label = None
    best_score = -np.inf
    for lab in range(1, tnum + 1):
        cy, cx = np.where(tlabeled == lab)
        area = len(cx)
        if area < 5:
            continue
        side_score = -cx.mean() if side == "left" else cx.mean()
        score = 3.0 * cy.max() + 0.2 * side_score + 0.01 * area
        if score > best_score:
            best_score = score
            best_label = lab

    if best_label is None:
        raise RuntimeError(f"No valid terminal component found on {side} side.")

    ty, tx = np.where(tlabeled == best_label)
    if method == "bbox":
        x_mid = 0.5 * (tx.min() + tx.max())
        y_mid = 0.5 * (ty.min() + ty.max())
    elif method == "centroid":
        x_mid = tx.mean()
        y_mid = ty.mean()
    else:
        raise ValueError("method must be 'bbox' or 'centroid'.")

    return float(x_mid), float(y_mid)


left_x, left_y = find_endpoint_midpoint(mask, side="left", end_band_frac=end_band_frac, method="bbox")
right_x, right_y = find_endpoint_midpoint(mask, side="right", end_band_frac=end_band_frac, method="bbox")

center_x = 0.5 * (left_x + right_x)
center_y = 0.5 * (left_y + right_y)

print("L-mid:", (left_x, left_y))
print("R-mid:", (right_x, right_y))
print("center:", (center_x, center_y))

# ============================================================
# 4. Generate horizontally aligned piecewise quadratic curve
# ============================================================
def make_curve(center, n_points=21, curve_half_width=40.0, curve_height=70.0, vertical_offset=0.0):
    cx, cy = center
    w = float(curve_half_width)
    height = float(curve_height)
    if w <= 0:
        raise ValueError("curve_half_width must be positive.")
    if height <= 0:
        raise ValueError("curve_height must be positive.")

    coeff = height / (w ** 2)
    u = np.linspace(-w, w, n_points)

    f = np.empty_like(u)
    left = u <= 0
    right = u >= 0
    f[left] = coeff * (u[left] + w) ** 2
    f[right] = coeff * (u[right] - w) ** 2

    x = cx + u
    y = cy + vertical_offset - f
    curve = np.stack([x, y], axis=1)
    return curve, u, f, coeff


curve, u, f, coeff = make_curve(
    center=(center_x, center_y),
    n_points=n_points,
    curve_half_width=curve_half_width,
    curve_height=curve_height,
    vertical_offset=vertical_offset,
)

print("coeff:", coeff)
print("curve left endpoint:", tuple(curve[0]))
print("curve center point:", tuple(curve[len(curve) // 2]))
print("curve right endpoint:", tuple(curve[-1]))

# ============================================================
# 5. Center curve save
# ============================================================
def display_to_mip_index(x_disp, y_disp):
    x_mip = int(round(x_disp))
    y_mip = int(round(H - 1 - y_disp))
    return x_mip, y_mip


curve_indices = np.asarray([display_to_mip_index(x, y) for x, y in curve], dtype=int)

with open(out_dir / "center_curve_points.csv", "w", newline="") as f_csv:
    writer = csv.writer(f_csv)
    writer.writerow(["idx", "x_display", "y_display", "u", "f", "x_mip", "y_mip"])
    for idx, ((x_disp, y_disp), u_val, f_val, (x_mip, y_mip)) in enumerate(zip(curve, u, f, curve_indices)):
        writer.writerow([idx, x_disp, y_disp, u_val, f_val, x_mip, y_mip])

# ============================================================
# 6. Generate rays as FULL LINES through c_i
# ============================================================
def get_theta_deg(i):
    if i in [0, 1, 18, 19]:
        return 0.5
    if i == 10:
        return 1.5
    return 0.6


def wrap_to_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def line_delta(start_angle, end_angle):
    """
    Minimal angle difference for unoriented lines.
    angle and angle + pi represent the same line.
    Return delta in [-pi/2, pi/2].
    """
    d = wrap_to_pi(end_angle - start_angle)
    if d > np.pi / 2:
        d -= np.pi
    elif d < -np.pi / 2:
        d += np.pi
    return d


def angle_of(p0, p1):
    v = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    return float(np.arctan2(v[1], v[0]))


def clip_full_line_to_image(origin, angle, W, H, eps=1e-8):
    """
    Clip the full line passing through origin with orientation angle.
    This is NOT a half-ray. The returned segment has two boundary points,
    and the origin lies between them if origin is inside the image.
    """
    ox, oy = np.asarray(origin, dtype=np.float64)
    dx, dy = np.cos(angle), np.sin(angle)

    candidates = []
    if abs(dx) > eps:
        for x in [0.0, float(W - 1)]:
            t = (x - ox) / dx
            y = oy + t * dy
            if -eps <= y <= (H - 1) + eps:
                candidates.append((t, x, y))
    if abs(dy) > eps:
        for y in [0.0, float(H - 1)]:
            t = (y - oy) / dy
            x = ox + t * dx
            if -eps <= x <= (W - 1) + eps:
                candidates.append((t, x, y))

    if len(candidates) < 2:
        raise RuntimeError("line does not intersect image rectangle properly")

    unique = []
    for t, x, y in candidates:
        p = np.array([x, y], dtype=np.float64)
        duplicate = False
        for _, xu, yu in unique:
            if np.linalg.norm(p - np.array([xu, yu])) < 1e-5:
                duplicate = True
                break
        if not duplicate:
            unique.append((t, x, y))

    if len(unique) < 2:
        raise RuntimeError("line clipping produced fewer than two unique points")

    unique = sorted(unique, key=lambda v: v[0])
    start = np.array([unique[0][1], unique[0][2]], dtype=np.float64)
    end = np.array([unique[-1][1], unique[-1][2]], dtype=np.float64)
    return start, end


def sample_segment_with_origin(start, end, origin, n):
    """
    Uniformly sample n points on the clipped full-line segment.
    Sampling covers the whole image chord. The origin is not forced to be an
    exact sample unless it falls on the linspace grid, but the segment passes
    through origin.
    """
    alpha = np.linspace(0.0, 1.0, int(n), dtype=np.float64)
    pts = start[None, :] + alpha[:, None] * (end - start)[None, :]
    return pts


def make_angles_for_interval(prev_angle, final_angle, theta_deg):
    """
    Generate line orientations from the previous interval orientation to the
    final orientation of c_i--c_{i+1}.
    The final orientation is exactly equivalent to final_angle.
    For line orientations, angle and angle+pi are identical.
    """
    theta = np.deg2rad(float(theta_deg))
    d = line_delta(prev_angle, final_angle)
    if abs(d) < 1e-12:
        return np.array([final_angle], dtype=np.float64)

    sign = 1.0 if d > 0 else -1.0
    n_steps = int(np.ceil(abs(d) / theta))
    n_steps = max(n_steps, 1)

    # Use exact theta spacing for all preceding rays; final ray is exactly final.
    end_equiv = prev_angle + d
    start = end_equiv - sign * n_steps * theta
    angles = start + sign * theta * np.arange(n_steps + 1, dtype=np.float64)
    angles[-1] = end_equiv
    return angles


def make_rays_from_centers(curve, ray_samples=200):
    centers = np.asarray(curve, dtype=np.float64)
    if centers.shape[0] != 21:
        raise ValueError(f"expected 21 centers, got {centers.shape[0]}")

    n_intervals = centers.shape[0] - 1
    chord_angles = np.asarray([angle_of(centers[i], centers[i + 1]) for i in range(n_intervals)], dtype=np.float64)

    ray_origins = []
    ray_segments = []
    ray_points = []
    ray_interval_ids = []
    ray_local_ids = []
    ray_angles = []
    ray_theta_deg = []

    for i in range(n_intervals):
        c0 = centers[i]
        final_angle = chord_angles[i]
        theta_deg = get_theta_deg(i)

        if i == 0:
            theta = np.deg2rad(theta_deg)
            # First interval has no previous line. Generate a small fan ending at c0--c1.
            angles = final_angle - theta * np.arange(first_interval_steps, -1, -1, dtype=np.float64)
        else:
            prev_angle = chord_angles[i - 1]
            angles = make_angles_for_interval(prev_angle, final_angle, theta_deg)

        for j, angle in enumerate(angles):
            start, end = clip_full_line_to_image(c0, angle, W, H)
            pts = sample_segment_with_origin(start, end, c0, ray_samples)

            ray_origins.append(c0)
            ray_segments.append(np.stack([start, end], axis=0))
            ray_points.append(pts)
            ray_interval_ids.append(i)
            ray_local_ids.append(j)
            ray_angles.append(angle)
            ray_theta_deg.append(theta_deg)

    ray_origins = np.asarray(ray_origins, dtype=np.float32)
    ray_segments = np.asarray(ray_segments, dtype=np.float32)
    ray_points = np.asarray(ray_points, dtype=np.float32)
    ray_interval_ids = np.asarray(ray_interval_ids, dtype=np.int32)
    ray_local_ids = np.asarray(ray_local_ids, dtype=np.int32)
    ray_angles = np.asarray(ray_angles, dtype=np.float32)
    ray_theta_deg = np.asarray(ray_theta_deg, dtype=np.float32)

    ray_directions = np.stack([np.cos(ray_angles), np.sin(ray_angles)], axis=1).astype(np.float32)
    ray_counts = np.asarray([np.sum(ray_interval_ids == i) for i in range(n_intervals)], dtype=np.int32)

    return ray_origins, ray_directions, ray_segments, ray_points, ray_interval_ids, ray_local_ids, ray_angles, ray_theta_deg, ray_counts


(
    ray_origins_display,
    ray_directions_display,
    ray_segments_display,
    ray_points_display,
    ray_interval_ids,
    ray_local_ids,
    ray_angles_rad,
    ray_theta_deg,
    ray_counts,
) = make_rays_from_centers(curve, ray_samples=ray_samples)

num_rays = ray_origins_display.shape[0]
print("ray_counts per interval:", ray_counts.tolist())
print("total generated rays:", num_rays)
print("ray_points_display shape:", ray_points_display.shape)

# ============================================================
# 7. Sample CBCT volume along generated full lines
#    using SimPX-style grid_sample + line integral
# ============================================================
def display_points_to_volume_xy(points_display, display_H):
    """
    Convert display coordinates to volume xy coordinates.

    display_mip = flipud(mip.T), so:
      x_vol = x_display
      y_vol = display_H - 1 - y_display

    Input:  (..., 2) [x_display, y_display]
    Output: (..., 2) [x_vol, y_vol]
    """
    pts = np.asarray(points_display, dtype=np.float32)
    out = pts.copy()
    out[..., 0] = pts[..., 0]
    out[..., 1] = (display_H - 1.0) - pts[..., 1]
    return out.astype(np.float32)


def load_cbct_nii_as_xyz(path, display_H, display_W):
    """
    Load a NIfTI CBCT volume and align it to (X, Y, Z).

    The generated line coordinates after display-to-volume conversion are
    interpreted as [x_vol, y_vol], so the sampling volume must be indexed as
    vol[x_vol, y_vol, z].

    This uses the same canonical NIfTI orientation as the MIP/mask generation:
      nii = nib.as_closest_canonical(nib.load(path))
      arr = nii.get_fdata(dtype=np.float32)

    Current display image shape is (display_H, display_W). Since
    display_mip = flipud(mip.T), display_W corresponds to X and display_H
    corresponds to Y.
    """
    nii_sample = nib.load(str(path))
    nii_sample = nib.as_closest_canonical(nii_sample)
    arr = nii_sample.get_fdata(dtype=np.float32)
    arr = np.squeeze(arr).astype(np.float32, copy=False)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume after squeeze, got shape {arr.shape}")

    # Expected after canonical loading: (X, Y, Z)
    if arr.shape[0] == display_W and arr.shape[1] == display_H:
        print(f"[load] NIfTI shape interpreted as (X,Y,Z): {arr.shape}")
        return arr

    # Guard branches for unexpected exported orientations.
    if arr.shape[0] == display_H and arr.shape[1] == display_W:
        print(f"[axis fix] NIfTI looked like (Y,X,Z): {arr.shape} -> (X,Y,Z)")
        return arr.transpose(1, 0, 2).copy()

    if arr.shape[1] == display_H and arr.shape[2] == display_W:
        print(f"[axis fix] NIfTI looked like (Z,Y,X): {arr.shape} -> (X,Y,Z)")
        return arr.transpose(2, 1, 0).copy()

    if arr.shape[1] == display_W and arr.shape[2] == display_H:
        print(f"[axis fix] NIfTI looked like (Z,X,Y): {arr.shape} -> (X,Y,Z)")
        return arr.transpose(1, 2, 0).copy()

    raise ValueError(
        f"Cannot align NIfTI volume shape {arr.shape} with display shape "
        f"(H={display_H}, W={display_W}). Expected one of "
        f"(X,Y,Z)=({display_W},{display_H},Z), "
        f"(Y,X,Z)=({display_H},{display_W},Z), "
        f"(Z,Y,X)=(Z,{display_H},{display_W}), or "
        f"(Z,X,Y)=(Z,{display_W},{display_H})."
    )


def render_pano_from_generated_lines(
    vol_np,
    ray_points_xy,
    ray_segments_xy,
    beta,
    batch_z=32,
    apply_inferior_boost=True,
):
    """
    SimPX-style line sampling on generated full lines.

    vol_np:          (X, Y, Z) float32
    ray_points_xy:   (R, S, 2), [x_vol, y_vol]
    ray_segments_xy: (R, 2, 2), segment endpoints in [x_vol, y_vol]
    beta:            scalar scale factor

    Returns:
      pano_raw: (Z, R) float32
        vertical axis = z slice, horizontal axis = generated line index
    """
    vol_np = np.asarray(vol_np, dtype=np.float32)
    X, Y, Z = vol_np.shape
    R, S, _ = ray_points_xy.shape

    print(f"[render] volume shape (X,Y,Z): {vol_np.shape}")
    print(f"[render] ray_points_xy shape (R,S,2): {ray_points_xy.shape}")
    print(f"[render] beta: {beta:.6e}, device: {device}")

    vol_t = torch.from_numpy(vol_np).to(device=device, dtype=torch.float32)
    pts_t = torch.from_numpy(ray_points_xy).to(device=device, dtype=torch.float32)

    x_vox = pts_t[..., 0]  # X-axis of vol[x,y,z]
    y_vox = pts_t[..., 1]  # Y-axis of vol[x,y,z]

    # grid_sample input slice is (B,1,X,Y). For grid_sample:
    #   grid[...,0] = width coordinate  -> y_vox normalized by Y
    #   grid[...,1] = height coordinate -> x_vox normalized by X
    grid_x = (2.0 * y_vox / (Y - 1.0)) - 1.0
    grid_y = (2.0 * x_vox / (X - 1.0)) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).to(torch.float32)  # (R,S,2)

    # Each clipped full line can have a different length.
    seg_t = torch.from_numpy(ray_segments_xy).to(device=device, dtype=torch.float32)
    seg_len = torch.linalg.norm(seg_t[:, 1, :] - seg_t[:, 0, :], dim=1)  # (R,)
    ds = (seg_len / float(S - 1)).view(1, R, 1)                         # (1,R,1)

    out = torch.empty((Z, R), device=device, dtype=torch.float32)

    with torch.no_grad():
        for z0 in range(0, Z, batch_z):
            z1 = min(Z, z0 + batch_z)
            B = z1 - z0

            # vol[:, :, z0:z1]: (X,Y,B) -> grid_sample input: (B,1,X,Y)
            vol_b = vol_t[:, :, z0:z1].permute(2, 0, 1).contiguous().unsqueeze(1)

            # grid_b: (B,R,S,2)
            grid_b = grid.unsqueeze(0).expand(B, -1, -1, -1)

            # sigma: (B,R,S)
            sigma = F.grid_sample(
                vol_b,
                grid_b,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(1)

            # SimPX-style formula: clamp -> bone-threshold ReLU -> line integral -> beta scaling
            sigma = torch.clamp(sigma, CLIP_LOW, CLIP_HIGH)
            mu = torch.relu(sigma - BONE_THR)
            stat = (mu[:, :, :-1] * ds).sum(dim=-1)  # (B,R)
            line = float(beta) * stat                # (B,R)

            if apply_inferior_boost:
                z_mid = Z // 2
                z_half = Z // 2
                z_rel = torch.arange(z0, z1, device=device, dtype=torch.float32) - float(z_mid)
                inferior_boost = 1.0 + 0.35 * torch.sigmoid(
                    (z_rel + 0.15 * z_half) / (0.25 * z_half + 1e-6)
                )
                line = line * inferior_boost[:, None]

            out[z0:z1] = line

    pano = out.flip(0).detach().cpu().numpy()
    pano = gaussian_filter(pano, (0.5, 0.9))
    return pano.astype(np.float32)


def propose_beta_from_pano(pano_raw, beta_now, target_clip=0.08, q=99.5):
    qv = float(np.percentile(pano_raw, q))
    if qv <= 1e-12:
        return float(beta_now), qv
    beta_new = float(beta_now) * (float(target_clip) / qv)
    return float(beta_new), qv


def pano_raw_to_uint8_rgba(pano_raw, clip_max=0.08, invert=False):
    x = np.asarray(pano_raw, dtype=np.float32)
    x = np.clip(x, 0.0, float(clip_max))
    x = x / (float(clip_max) + 1e-6)

    if invert:
        x = 1.0 - x

    x_u8 = (x * 255.0 + 0.5).astype(np.uint8)
    rgba = np.stack([x_u8, x_u8, x_u8, np.full_like(x_u8, 255)], axis=-1)
    return rgba


# Convert generated display-line coordinates to volume xy coords
ray_points_xy = display_points_to_volume_xy(ray_points_display, H)
ray_segments_xy = display_points_to_volume_xy(ray_segments_display, H)

# Load actual CBCT NIfTI volume
vol_nii = load_cbct_nii_as_xyz(sampling_nii_path, display_H=H, display_W=W)

# First pass: estimate beta under fixed display window
pano_raw_1 = render_pano_from_generated_lines(
    vol_nii,
    ray_points_xy,
    ray_segments_xy,
    beta=SIMPX_BETA_INIT,
    batch_z=32,
    apply_inferior_boost=True,
)

beta_new, qv = propose_beta_from_pano(
    pano_raw_1,
    SIMPX_BETA_INIT,
    target_clip=CLIP_MAX,
    q=BETA_PERCENTILE,
)

print(
    f"[beta suggest] current={SIMPX_BETA_INIT:.3e}, "
    f"p{BETA_PERCENTILE}={qv:.6g}, suggested={beta_new:.3e}, clip_max={CLIP_MAX}"
)

# Second pass: render with suggested beta
pano_raw = render_pano_from_generated_lines(
    vol_nii,
    ray_points_xy,
    ray_segments_xy,
    beta=beta_new,
    batch_z=32,
    apply_inferior_boost=True,
)

# Save SimPX-style line-sampling output as PNG only.
pano_rgba = pano_raw_to_uint8_rgba(pano_raw, clip_max=CLIP_MAX, invert=False)
Image.fromarray(pano_rgba, mode="RGBA").save(out_dir / "line_pano_final.png")

print("line_pano_raw shape:", pano_raw.shape)
print("saved:", out_dir / "line_pano_final.png")

# ============================================================
# 8. Save ray metadata
# ============================================================
def display_points_to_mip_points(points_display):
    points_display = np.asarray(points_display, dtype=np.float32)
    points_mip = points_display.copy()
    points_mip[..., 0] = points_display[..., 0]
    points_mip[..., 1] = (H - 1) - points_display[..., 1]
    return points_mip.astype(np.float32)


ray_origins_mip = display_points_to_mip_points(ray_origins_display)
ray_segments_mip = display_points_to_mip_points(ray_segments_display)
ray_points_mip = display_points_to_mip_points(ray_points_display)

with open(out_dir / "rays.csv", "w", newline="") as f_csv:
    writer = csv.writer(f_csv)
    writer.writerow([
        "ray_idx", "interval_i", "local_j", "theta_deg",
        "origin_x_display", "origin_y_display",
        "dir_x_display", "dir_y_display", "angle_deg",
        "start_x_display", "start_y_display", "end_x_display", "end_y_display",
    ])
    for r in range(num_rays):
        writer.writerow([
            r,
            int(ray_interval_ids[r]),
            int(ray_local_ids[r]),
            float(ray_theta_deg[r]),
            float(ray_origins_display[r, 0]),
            float(ray_origins_display[r, 1]),
            float(ray_directions_display[r, 0]),
            float(ray_directions_display[r, 1]),
            float(np.rad2deg(ray_angles_rad[r])),
            float(ray_segments_display[r, 0, 0]),
            float(ray_segments_display[r, 0, 1]),
            float(ray_segments_display[r, 1, 0]),
            float(ray_segments_display[r, 1, 1]),
        ])

# ============================================================
# 8. Checks for c10
# ============================================================
def point_line_distance(p, a, b):
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = b - a
    return abs(np.cross(v, p - a)) / (np.linalg.norm(v) + 1e-12)


c10_id = 10
sel10 = np.where(ray_interval_ids == c10_id)[0]
c10 = curve[10]
c11 = curve[11]

check_rows = []
for r in sel10:
    p0 = ray_segments_display[r, 0]
    p1 = ray_segments_display[r, 1]
    err_c10 = point_line_distance(c10, p0, p1)
    err_c11_line = point_line_distance(c11, p0, p1) if r == sel10[-1] else np.nan
    check_rows.append({
        "ray_idx": int(r),
        "local_j": int(ray_local_ids[r]),
        "theta_deg": float(ray_theta_deg[r]),
        "angle_deg": float(np.rad2deg(ray_angles_rad[r])),
        "distance_c10_to_line": float(err_c10),
        "distance_c11_to_last_line": float(err_c11_line),
    })

with open(out_dir / "check_c10.csv", "w", newline="") as f_csv:
    writer = csv.DictWriter(f_csv, fieldnames=list(check_rows[0].keys()))
    writer.writeheader()
    writer.writerows(check_rows)

print("c10 ray count:", len(sel10))
print("c10 max distance to line:", max(row["distance_c10_to_line"] for row in check_rows))
print("last c10 line distance to c11:", check_rows[-1]["distance_c11_to_last_line"])

# ============================================================
# 9. Visualizations
# ============================================================
plt.figure(figsize=(8, 8))
plt.imshow(display_mip, cmap="gray")
plt.scatter([left_x, right_x], [left_y, right_y], c="red", s=120, marker="o", label="L/R endpoint midpoints")
plt.scatter([center_x], [center_y], c="blue", s=160, marker="x", linewidths=3, label="center")
plt.plot([curve[0, 0], curve[-1, 0]], [curve[0, 1], curve[-1, 1]], color="cyan", linewidth=1.5, linestyle="--", label="curve endpoint baseline")
plt.plot(curve[:, 0], curve[:, 1], color="yellow", linewidth=2, label="center curve")
plt.scatter(curve[:, 0], curve[:, 1], c="yellow", s=35)
for idx, (x, y) in enumerate(curve):
    if idx in [0, len(curve) // 2, len(curve) - 1]:
        plt.text(x + 3, y, f"c{idx}", color="yellow", fontsize=10)
plt.title("Axial MIP - Center Curve")
plt.axis("off")
plt.legend(loc="lower right")
plt.savefig(out_dir / "mip_axial_center_curve.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(display_mip, cmap="gray")
for r in range(num_rays):
    p0 = ray_segments_display[r, 0]
    p1 = ray_segments_display[r, 1]
    plt.plot([p0[0], p1[0]], [p0[1], p1[1]], color="lime", linewidth=0.35, alpha=0.10)
plt.plot(curve[:, 0], curve[:, 1], color="yellow", linewidth=2, label="center curve")
plt.scatter(curve[:, 0], curve[:, 1], c="yellow", s=35)
plt.scatter([center_x], [center_y], c="blue", s=160, marker="x", linewidths=3, label="center")
plt.title(f"Full Lines through Rotation Centers, N={num_rays}")
plt.axis("off")
plt.legend(loc="lower right")
plt.savefig(out_dir / "mip_axial_rays.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(display_mip, cmap="gray")
for r in sel10:
    p0 = ray_segments_display[r, 0]
    p1 = ray_segments_display[r, 1]
    plt.plot([p0[0], p1[0]], [p0[1], p1[1]], color="red", linewidth=0.9, alpha=0.65)
plt.plot(curve[:, 0], curve[:, 1], color="yellow", linewidth=3, label="center curve")
plt.scatter([c10[0]], [c10[1]], c="red", s=180, marker="x", linewidths=4, label="c10")
plt.scatter([c11[0]], [c11[1]], c="magenta", s=120, marker="o", label="c11")
# final line reference c10--c11 as a full line
p0, p1 = clip_full_line_to_image(c10, angle_of(c10, c11), W, H)
plt.plot([p0[0], p1[0]], [p0[1], p1[1]], color="cyan", linewidth=1.5, linestyle="--", label="c10--c11 line")
plt.title("c10 Full Lines Only")
plt.axis("off")
plt.legend(loc="lower right")
plt.savefig(out_dir / "check_c10_ray_sampling.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(display_mip, cmap="gray")
step = max(1, num_rays // 80)
for r in range(0, num_rays, step):
    pts = ray_points_display[r]
    plt.plot(pts[:, 0], pts[:, 1], color="lime", linewidth=0.5, alpha=0.4)
# always include all c10 lines
for r in sel10:
    pts = ray_points_display[r]
    plt.plot(pts[:, 0], pts[:, 1], color="red", linewidth=0.7, alpha=0.75)
plt.plot(curve[:, 0], curve[:, 1], color="yellow", linewidth=2, label="center curve")
plt.scatter(curve[:, 0], curve[:, 1], c="yellow", s=35)
plt.scatter([center_x], [center_y], c="blue", s=160, marker="x", linewidths=3, label="center")
plt.title("Sampled Points on Full Lines")
plt.axis("off")
plt.legend(loc="lower right")
plt.savefig(out_dir / "mip_axial_ray_sample_points.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

print("Saved outputs to:", out_dir)
print("DONE")
