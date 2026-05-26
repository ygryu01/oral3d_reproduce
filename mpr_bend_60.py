import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")

import argparse
import glob
import re
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import cbct_simpx2 as sim

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None


def adj_normals(n):
    # same heuristic used inside sim.render_pano()
    N = n.shape[0]
    u = torch.linspace(0, 1, N, device=n.device)
    m = torch.abs(u - 0.5) > 0.30
    out = n.clone()
    out[m] = F.normalize(
        0.85 * n[m] +
        0.15 * torch.stack([
            torch.zeros_like(n[m, 0]),
            torch.sign(n[m, 1]),
            torch.zeros_like(n[m, 0])
        ], 1),
        dim=1
    )
    return out


def grid_xy(cl, nxy, H, W, U, S, depth_vox, mask_dist=None):
    """
    Build 2D sampling grid for warping MPR slice (U,S) -> CBCT axial plane (H,W).

    MPR slice axes:
      - height axis: U (along curve)
      - width axis:  S (thickness samples t)

    grid[...,0] -> width  (t index, S)
    grid[...,1] -> height (u index, U)
    """
    if cKDTree is None:
        raise RuntimeError("scipy is required for cKDTree.")

    cl = np.asarray(cl, np.float32)
    nxy = np.asarray(nxy, np.float32)

    # This is essential. If len(cl) != U, idx clipping folds the curve.
    if cl.shape[0] != U:
        raise ValueError(f"centerline length must equal MPR U. len(cl)={cl.shape[0]}, U={U}")

    x = np.arange(H, dtype=np.float32)
    y = np.arange(W, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([xx.reshape(-1), yy.reshape(-1)], 1)

    tree = cKDTree(cl)
    dist, idx = tree.query(pts, k=1)

    c = cl[idx]
    n = nxy[idx]

    d = pts - c
    t_vox = (d * n).sum(1).astype(np.float32)

    t_min = -0.5 * float(depth_vox)
    t_max =  0.5 * float(depth_vox)
    t_vox = np.clip(t_vox, t_min, t_max)

    t_idx = (t_vox - t_min) / (t_max - t_min + 1e-6) * (S - 1)
    u_idx = idx.astype(np.float32)  # no clipping needed if len(cl)==U

    gx = (2.0 * t_idx / (S - 1)) - 1.0
    gy = (2.0 * u_idx / (U - 1)) - 1.0

    g = np.stack([gx, gy], 1).reshape(H, W, 2).astype(np.float32)

    if mask_dist is not None:
        mask = dist.reshape(H, W) > float(mask_dist)
        g[mask] = 2.0

    return g


def make_mpr_path(mpr_root, mpr_pattern, subject_code):
    """
    Build MPR path from pattern.

    Examples:
      case_{subject_code}.nii.gz
      mpr_sigma_{subject_code}_200x350x60.nii.gz
    """
    return os.path.join(str(mpr_root), str(mpr_pattern).format(subject_code=str(subject_code)))


def _pattern_to_regex(mpr_pattern):
    """
    Convert filename pattern with {subject_code} into regex.
    """
    marker = "__SUBJECT_CODE__"
    tmp = str(mpr_pattern).replace("{subject_code}", marker)
    esc = re.escape(tmp)
    esc = esc.replace(re.escape(marker), r"(?P<subject_code>.+)")
    return re.compile(r"^" + esc + r"$")


def load_mpr_nii_as_zus(mpr_path):
    """
    Current model output:
        shape = (60, 200, 350)
        axis  = (thickness, height, width)

    Bending convention:
        shape = (Z, U, S)
        axis  = (height, curve, thickness)

    Therefore:
        (60, 200, 350) -> (200, 350, 60)
    """
    nii = nib.load(mpr_path)
    mpr = nii.get_fdata(dtype=np.float32)

    print("[MPR raw]", mpr_path)
    print("  shape:", mpr.shape, "min:", float(mpr.min()), "max:", float(mpr.max()))

    if mpr.ndim != 3:
        raise ValueError(f"MPR nii must be 3D, got shape={mpr.shape}")

    if mpr.shape == (60, 200, 350):
        mpr = np.transpose(mpr, (1, 2, 0))  # [T,H,W] -> [Z,U,S]
    elif mpr.shape == (200, 350, 60):
        pass  # already [Z,U,S]
    else:
        raise ValueError(
            f"Expected MPR shape (60,200,350) or (200,350,60), got {mpr.shape}."
        )

    print("[MPR for bend]")
    print("  shape:", mpr.shape, "min:", float(mpr.min()), "max:", float(mpr.max()))
    return mpr


@torch.no_grad()
def bend(subject_code, out_path,
         mpr_root="/home/alphayoung8/log1/oral3d_reproduce/result/TEST",
         mpr_pattern="case_{subject_code}.nii.gz",
         cbct_root="/home/alphayoung8/log1/oral3d_reproduce/data/cbct_nii",
         curve_root="/home/alphayoung8/log1/oral3d_reproduce/shifted_curves",
         z_bs=16,
         device="cuda",
         mpr_flipz=False,
         depth_vox=60.0,
         mask_ratio=0.6,
         mode_tag="bend"):
    subject_code = str(subject_code)

    nii_path = os.path.join(cbct_root, f"{subject_code}.nii.gz")
    mpr_path = make_mpr_path(mpr_root, mpr_pattern, subject_code)
    sk_path = os.path.join(curve_root, f"shifted_curve_{subject_code}.png")

    if not os.path.exists(nii_path):
        raise FileNotFoundError(f"CBCT not found: {nii_path}")
    if not os.path.exists(mpr_path):
        raise FileNotFoundError(f"MPR not found: {mpr_path}")
    if not os.path.exists(sk_path):
        raise FileNotFoundError(f"curve not found: {sk_path}")

    nii = nib.load(nii_path)
    H, W, Z0 = nii.shape
    print("[CBCT ref]", nii_path)
    print("  shape:", nii.shape)

    mpr = load_mpr_nii_as_zus(mpr_path)
    Z, U, S = mpr.shape

    if mpr_flipz:
        mpr = mpr[::-1]

    # Existing logic: use cbct_simpx2.load_centerline() and compute_normals().
    # Critical change: centerline sample count must match MPR U.
    old_num_x = getattr(sim, "NUM_X", None)
    sim.NUM_X = int(U)
    cl = sim.load_centerline(sk_path, H, W)
    if old_num_x is not None:
        sim.NUM_X = old_num_x

    n3 = sim.compute_normals(cl)
    n3 = adj_normals(n3)

    cl_np = cl.detach().cpu().numpy().astype(np.float32)
    nxy_np = n3[:, :2].detach().cpu().numpy().astype(np.float32)

    print("[curve]")
    print("  path:", sk_path)
    print("  cl shape:", cl_np.shape)
    print("  nxy shape:", nxy_np.shape)
    print("[bend axes]")
    print("  Z,U,S:", Z, U, S)
    print("  depth_vox:", float(depth_vox))

    mask_dist = float(mask_ratio) * float(depth_vox) if mask_ratio > 0 else None

    g = grid_xy(cl_np, nxy_np, H, W, U, S, depth_vox, mask_dist=mask_dist)
    g = torch.from_numpy(g).to(device=device, dtype=torch.float32).unsqueeze(0)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    tmp_npy = out_path + ".tmp.npy"
    out = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float32, shape=(H, W, Z))

    for z0 in range(0, Z, int(z_bs)):
        z1 = min(Z, z0 + int(z_bs))
        B = z1 - z0

        sl = np.asarray(mpr[z0:z1], dtype=np.float32)  # (B,U,S)
        x = torch.from_numpy(sl).to(device=device).unsqueeze(1)  # (B,1,U,S)
        gb = g.expand(B, -1, -1, -1)

        y = F.grid_sample(x, gb, mode="bilinear", padding_mode="zeros", align_corners=True)
        y = y.squeeze(1).detach().cpu().numpy().astype(np.float32)  # (B,H,W)

        out[:, :, z0:z1] = np.transpose(y, (1, 2, 0))

        if (z0 // int(z_bs)) % 4 == 0:
            print(f"[{mode_tag}] z {z1:4d}/{Z} (batch={B})")

    out.flush()
    img = nib.Nifti1Image(np.asarray(out), affine=nii.affine, header=nii.header)
    nib.save(img, out_path)

    try:
        os.remove(tmp_npy)
    except Exception:
        pass

    print("DONE:", out_path)


def find_subject_codes(mpr_root, mpr_pattern):
    """
    Find subject codes from mpr_root using mpr_pattern.

    Examples:
      pattern = "case_{subject_code}.nii.gz"
      pattern = "mpr_sigma_{subject_code}_200x350x60.nii.gz"
    """
    if "{subject_code}" not in str(mpr_pattern):
        raise ValueError("mpr_pattern must contain '{subject_code}'.")

    root = str(mpr_root)
    regex = _pattern_to_regex(mpr_pattern)

    paths = sorted(glob.glob(os.path.join(root, "*.nii.gz")))
    codes = []
    for p in paths:
        name = os.path.basename(p)
        m = regex.match(name)
        if m is not None:
            codes.append(m.group("subject_code"))

    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject_code", type=str, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--z_bs", type=int, default=16)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--mpr_flipz", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--depth_vox", type=float, default=60.0)
    ap.add_argument("--mask_ratio", type=float, default=0.6)

    ap.add_argument("--mpr_root", type=str, default="/home/alphayoung8/log1/oral3d_reproduce/result/TEST")
    ap.add_argument("--mpr_pattern", type=str, default="case_{subject_code}.nii.gz",
                    help="MPR filename pattern. Examples: case_{subject_code}.nii.gz or mpr_sigma_{subject_code}_200x350x60.nii.gz")
    ap.add_argument("--cbct_root", type=str, default="/home/alphayoung8/log1/oral3d_reproduce/data/cbct_nii")
    ap.add_argument("--curve_root", type=str, default="/home/alphayoung8/log1/oral3d_reproduce/shifted_curves")
    ap.add_argument("--out_root", type=str, default="/home/alphayoung8/log1/oral3d_reproduce/bent_result_fixed")

    args = ap.parse_args()
    dev = "cpu" if args.cpu else "cuda"

    if args.all:
        subject_codes = find_subject_codes(args.mpr_root, args.mpr_pattern)
    else:
        if args.subject_code is None:
            raise ValueError("Use --subject_code {code} or --all")
        subject_codes = [str(args.subject_code)]

    print("[INFO] subjects:", len(subject_codes))
    print("[INFO] mpr_root:", args.mpr_root)
    print("[INFO] mpr_pattern:", args.mpr_pattern)
    os.makedirs(args.out_root, exist_ok=True)

    n_done = n_skip = n_fail = 0

    for subject_code in subject_codes:
        out_path = os.path.join(args.out_root, f"mpr_bent_{subject_code}.nii.gz")
        if args.skip_existing and os.path.exists(out_path):
            print(f"[SKIP] {subject_code}: output exists")
            n_skip += 1
            continue

        required = [
            make_mpr_path(args.mpr_root, args.mpr_pattern, subject_code),
            os.path.join(args.cbct_root, f"{subject_code}.nii.gz"),
            os.path.join(args.curve_root, f"shifted_curve_{subject_code}.png"),
        ]
        missing = [p for p in required if not os.path.exists(p)]
        if missing:
            print(f"[SKIP] {subject_code}: missing files")
            for p in missing:
                print("  -", p)
            n_skip += 1
            continue

        print("\n[RUN]", subject_code)
        try:
            bend(
                subject_code=subject_code,
                out_path=out_path,
                mpr_root=args.mpr_root,
                mpr_pattern=args.mpr_pattern,
                cbct_root=args.cbct_root,
                curve_root=args.curve_root,
                z_bs=args.z_bs,
                device=dev,
                mpr_flipz=args.mpr_flipz,
                depth_vox=args.depth_vox,
                mask_ratio=args.mask_ratio,
            )
            n_done += 1
        except Exception as e:
            print(f"[FAIL] {subject_code}: {repr(e)}")
            n_fail += 1

    print("\n[SUMMARY]")
    print("  done:", n_done)
    print("  skip:", n_skip)
    print("  fail:", n_fail)


if __name__ == "__main__":
    main()
