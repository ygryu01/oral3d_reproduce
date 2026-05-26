import os
import re
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from PIL import Image


def _to_u8(x, vmin=None, vmax=None):
    x = np.asarray(x, dtype=np.float32)

    if vmin is None:
        vmin = float(np.percentile(x, 1.0))
    if vmax is None:
        vmax = float(np.percentile(x, 99.0))

    if vmax <= vmin + 1e-6:
        vmax = vmin + 1.0

    y = np.clip((x - vmin) / (vmax - vmin), 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


def list_subject_codes(nii_root: str):
    nii_root = Path(nii_root)

    if not nii_root.is_dir():
        raise FileNotFoundError(f"nii_root not found: {nii_root}")

    codes = []
    pattern = re.compile(r"^(.+)\.nii\.gz$", re.IGNORECASE)

    for p in nii_root.glob("*.nii.gz"):
        m = pattern.match(p.name)
        if m is None:
            continue

        code = m.group(1)

        if code.isdigit():
            codes.append(int(code))

    codes.sort()
    return codes


def find_curve(subject_code: int, curve_dir: str):
    curve_dir = Path(curve_dir)

    for ext in ("png", "jpg", "jpeg"):
        p = curve_dir / f"shifted_curve_{subject_code}.{ext}"
        if p.is_file():
            return str(p)

    return None


@torch.no_grad()
def render_mpr_200x350x60(
    sim,
    vol,
    centerline,
    normals,
    out_npy,
    batch_z=16,
    mode="sigma",
    target_z=200,
    num_t=60,
    thickness_vox=60.0,
    flip_z=True,
):
    """
    Output:
        .npy shape = (target_z, 350, 60)

    axes:
        axis 0: z 방향
        axis 1: u 방향, dental arch를 따라가는 방향
        axis 2: t 방향, normal 방향 두께
    """
    assert mode in ("sigma", "mu")

    H, W, Z = vol.shape
    N = int(centerline.shape[0])
    S = int(num_t)

    if N != 350:
        raise ValueError(f"centerline length must be 350, but got {N}")

    # -----------------------------------------------------
    # z sampling
    # -----------------------------------------------------
    if target_z is None:
        z_ids = torch.arange(0, Z, device=sim.device).long()
    else:
        target_z = int(target_z)

        if Z == target_z:
            z_ids = torch.arange(0, Z, device=sim.device).long()
        else:
            print(f"[warn] volume Z={Z}, but target_z={target_z}. Uniform z resampling will be used.")
            z_ids = torch.linspace(
                0,
                Z - 1,
                target_z,
                device=sim.device,
                dtype=torch.float32,
            ).round().long()

    ZW = int(z_ids.numel())

    # -----------------------------------------------------
    # normal adjustment: sim.render_pano와 같은 계열
    # -----------------------------------------------------
    u = torch.linspace(0, 1, N, device=sim.device)
    ramus_mask = torch.abs(u - 0.5) > 0.30

    normals_adj = normals.clone()

    normals_adj[ramus_mask] = F.normalize(
        0.85 * normals[ramus_mask]
        + 0.15 * torch.stack(
            [
                torch.zeros_like(normals[ramus_mask, 0]),
                torch.sign(normals[ramus_mask, 1]),
                torch.zeros_like(normals[ramus_mask, 0]),
            ],
            dim=1,
        ),
        dim=1,
    )

    # -----------------------------------------------------
    # normal 방향 t sampling
    # thickness_vox=60이면 normal 방향으로 총 60 voxel 폭을 샘플링
    # num_t=60이면 output thickness dimension도 60
    # -----------------------------------------------------
    t = torch.linspace(
        -float(thickness_vox) / 2.0,
        float(thickness_vox) / 2.0,
        S,
        device=sim.device,
        dtype=torch.float32,
    )

    pts = centerline[:, None, :] + normals_adj[:, None, :2] * t[None, :, None]

    x_vox = pts[..., 0]
    y_vox = pts[..., 1]

    # grid_sample convention
    # grid[..., 0] = width axis = y_vox / W
    # grid[..., 1] = height axis = x_vox / H
    grid_x = (2.0 * y_vox / (W - 1.0)) - 1.0
    grid_y = (2.0 * x_vox / (H - 1.0)) - 1.0

    grid = torch.stack([grid_x, grid_y], dim=-1).to(torch.float32)  # (N, S, 2)

    # -----------------------------------------------------
    # output memmap
    # -----------------------------------------------------
    out_npy = str(out_npy)

    mm = np.lib.format.open_memmap(
        out_npy,
        mode="w+",
        dtype=np.float32,
        shape=(ZW, N, S),
    )

    # debug projection
    front = np.full((ZW, N), -np.inf, dtype=np.float32)  # max over t
    top = np.full((N, S), -np.inf, dtype=np.float32)     # max over z

    # -----------------------------------------------------
    # batch loop over z
    # -----------------------------------------------------
    for z0 in range(0, ZW, int(batch_z)):
        z1 = min(ZW, z0 + int(batch_z))
        B = z1 - z0

        z_batch = z_ids[z0:z1]

        # vol: (H, W, Z)
        # vol_b: (B, 1, H, W)
        vol_b = vol[:, :, z_batch].permute(2, 0, 1).contiguous().unsqueeze(1)

        grid_b = grid.unsqueeze(0).expand(B, -1, -1, -1)

        sigma = F.grid_sample(
            vol_b,
            grid_b,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1)  # (B, N, S)

        # intensity preprocessing
        sigma = torch.clamp(sigma, 0.0, 3999.0)

        if mode == "sigma":
            val = sigma
        else:
            val = torch.relu(sigma - float(sim.BONE_THR))

        val_np = val.detach().cpu().numpy().astype(np.float32)

        if flip_z:
            d0 = ZW - z1
            d1 = ZW - z0

            mm[d0:d1, :, :] = val_np[::-1]
            front[d0:d1, :] = np.maximum(
                front[d0:d1, :],
                val_np.max(axis=2)[::-1],
            )
        else:
            mm[z0:z1, :, :] = val_np
            front[z0:z1, :] = np.maximum(
                front[z0:z1, :],
                val_np.max(axis=2),
            )

        top = np.maximum(top, val_np.max(axis=0))

        print(f"[MPR] z {z1:4d}/{ZW} | batch={B}")

    mm.flush()

    return front, top


def save_mpr_as_nii(out_npy, out_nii, layout="model"):
    """
    Save generated MPR npy as NIfTI.

    out_npy shape:
        [Z, U, T] = [200, 350, 60]

    layout="model":
        save as [T, Z, U] = [60, 200, 350]
        This matches the current Oral-3D model target/output convention.

    layout="zut":
        save as [Z, U, T] = [200, 350, 60]
        This preserves the MPR generation coordinate convention.
    """
    mpr_zut = np.asarray(np.load(out_npy, mmap_mode="r"), dtype=np.float32)

    if mpr_zut.ndim != 3:
        raise ValueError(f"MPR npy must be 3D, got shape={mpr_zut.shape}")

    if layout == "model":
        mpr_save = np.transpose(mpr_zut, (2, 0, 1))  # [Z,U,T] -> [T,Z,U]
    elif layout == "zut":
        mpr_save = mpr_zut
    else:
        raise ValueError(f"Unknown nii layout: {layout}")

    affine = np.eye(4, dtype=np.float32)
    img = nib.Nifti1Image(mpr_save.astype(np.float32), affine=affine)
    img.header.set_data_dtype(np.float32)
    nib.save(img, str(out_nii))

    return tuple(mpr_save.shape)


def process_one(
    sim,
    subject_code,
    nii_root,
    curve_dir,
    out_dir,
    mode="sigma",
    batch_z=16,
    target_z=200,
    mpr_w=350,
    thickness=60,
    thickness_vox=60.0,
    nii_layout="model",
    overwrite=False,
):
    nii_path = Path(nii_root) / f"{subject_code}.nii.gz"
    curve_path = find_curve(subject_code, curve_dir)

    if not nii_path.is_file():
        raise FileNotFoundError(f"NII not found: {nii_path}")

    if curve_path is None:
        raise FileNotFoundError(
            f"shifted curve not found: {Path(curve_dir) / f'shifted_curve_{subject_code}.png'}"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_npy = out_dir / f"mpr_{mode}_{subject_code}_200x350x60.npy"
    out_nii = out_dir / f"mpr_{mode}_{subject_code}_200x350x60.nii.gz"
    out_front_png = out_dir / f"mpr_front_{mode}_{subject_code}.png"
    out_top_png = out_dir / f"mpr_top_{mode}_{subject_code}.png"
    out_meta = out_dir / f"mpr_meta_{subject_code}.txt"

    if out_npy.is_file() and not overwrite:
        if not out_nii.is_file():
            nii_shape = save_mpr_as_nii(out_npy, out_nii, layout=nii_layout)
            print(f"[nii saved] subject={subject_code}: {out_nii}, shape={nii_shape}")
        else:
            print(f"[skip] subject={subject_code}: already exists {out_npy} and {out_nii}")
        return

    print(f"[start] subject={subject_code}")
    print(f"  nii   : {nii_path}")
    print(f"  curve : {curve_path}")

    # cbct_simpx2.py의 load_centerline은 sim.NUM_X를 사용하므로 여기서 mpr_w로 설정
    sim.NUM_X = int(mpr_w)

    vol_np = nib.load(str(nii_path)).get_fdata(dtype=np.float32)
    vol = torch.from_numpy(vol_np).to(device=sim.device, dtype=torch.float32)

    centerline = sim.load_centerline(curve_path, vol.shape[0], vol.shape[1])
    normals = sim.compute_normals(centerline)

    front, top = render_mpr_200x350x60(
        sim=sim,
        vol=vol,
        centerline=centerline,
        normals=normals,
        out_npy=out_npy,
        batch_z=batch_z,
        mode=mode,
        target_z=target_z,
        num_t=thickness,
        thickness_vox=thickness_vox,
        flip_z=True,
    )

    # debug projection 저장
    Image.fromarray(_to_u8(front), mode="L").save(out_front_png)
    Image.fromarray(_to_u8(top), mode="L").save(out_top_png)

    # shape 확인
    mpr = np.load(out_npy, mmap_mode="r")
    shape = tuple(mpr.shape)

    if shape != (int(target_z), int(mpr_w), int(thickness)):
        raise RuntimeError(
            f"Unexpected MPR shape: {shape}, "
            f"expected {(int(target_z), int(mpr_w), int(thickness))}"
        )

    # NIfTI 저장
    nii_shape = save_mpr_as_nii(out_npy, out_nii, layout=nii_layout)

    meta = (
        f"subject_code: {subject_code}\n"
        f"nii_path: {nii_path}\n"
        f"curve_path: {curve_path}\n"
        f"volume_shape_H_W_Z: {tuple(vol_np.shape)}\n"
        f"mpr_shape_z_u_t: {shape}\n"
        f"nii_layout: {nii_layout}\n"
        f"nii_shape: {nii_shape}\n"
        f"mode: {mode}\n"
        f"target_z: {target_z}\n"
        f"mpr_w: {mpr_w}\n"
        f"thickness_samples: {thickness}\n"
        f"thickness_vox: {thickness_vox}\n"
        f"out_npy: {out_npy}\n"
        f"out_nii: {out_nii}\n"
        f"out_front_png: {out_front_png}\n"
        f"out_top_png: {out_top_png}\n"
    )

    out_meta.write_text(meta, encoding="utf-8")

    print(f"[done] subject={subject_code}")
    print(f"  mpr npy shape: {shape}")
    print(f"  mpr nii shape: {nii_shape}")
    print(f"  npy      : {out_npy}")
    print(f"  nii      : {out_nii}")
    print(f"  front png: {out_front_png}")
    print(f"  top png  : {out_top_png}")

    del vol_np, vol, centerline, normals
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--nii_root",
        default="/home/alphayoung8/log1/oral3d_reproduce/data/cbct_nii",
    )
    ap.add_argument(
        "--curve_dir",
        default="/home/alphayoung8/log1/oral3d_reproduce/shifted_curves",
    )
    ap.add_argument(
        "--out_dir",
        default="/home/alphayoung8/log1/oral3d_reproduce/mpr_200x350x60",
    )

    ap.add_argument("--subject_code", default="all")
    ap.add_argument("--mode", choices=["sigma", "mu"], default="sigma")
    ap.add_argument("--batch_z", type=int, default=16)

    # pano 200x350에 맞춤
    ap.add_argument("--target_z", type=int, default=200)
    ap.add_argument("--mpr_w", type=int, default=350)

    # 두께 60
    ap.add_argument("--thickness", type=int, default=60)
    ap.add_argument("--thickness_vox", type=float, default=60.0)

    # NIfTI 저장 layout
    ap.add_argument(
        "--nii_layout",
        choices=["model", "zut"],
        default="model",
        help="model: save [60,200,350]. zut: save [200,350,60].",
    )

    ap.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()

    import cbct_simpx2 as sim

    os.makedirs(args.out_dir, exist_ok=True)

    if str(args.subject_code).lower() == "all":
        codes = list_subject_codes(args.nii_root)
    else:
        codes = [
            int(x.strip())
            for x in str(args.subject_code).split(",")
            if x.strip()
        ]

    if len(codes) == 0:
        raise RuntimeError(f"No subject codes found in {args.nii_root}")

    print(f"subjects: {codes}")
    print(f"target MPR npy shape: ({args.target_z}, {args.mpr_w}, {args.thickness})")
    if args.nii_layout == "model":
        print(f"target MPR nii shape: ({args.thickness}, {args.target_z}, {args.mpr_w})")
    else:
        print(f"target MPR nii shape: ({args.target_z}, {args.mpr_w}, {args.thickness})")

    ok = 0
    fail = 0

    for idx, code in enumerate(codes, 1):
        try:
            print(f"\n[{idx}/{len(codes)}] subject={code}")

            process_one(
                sim=sim,
                subject_code=code,
                nii_root=args.nii_root,
                curve_dir=args.curve_dir,
                out_dir=args.out_dir,
                mode=args.mode,
                batch_z=args.batch_z,
                target_z=args.target_z,
                mpr_w=args.mpr_w,
                thickness=args.thickness,
                thickness_vox=args.thickness_vox,
                nii_layout=args.nii_layout,
                overwrite=args.overwrite,
            )

            ok += 1

        except Exception as e:
            fail += 1
            print(f"[FAIL] subject={code}: {repr(e)}")

    print(f"\nDONE. ok={ok}, fail={fail}, out_dir={args.out_dir}")


if __name__ == "__main__":
    main()
