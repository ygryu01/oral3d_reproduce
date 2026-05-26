# cbct_simpx_exe_200x350.py
import os
import re
import argparse
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def list_subject_codes(nii_root: str):
    """
    nii_root 안의 {subject_code}.nii.gz 파일들을 찾아 subject_code 목록 반환.
    예: /home/.../data/cbct_nii/26.nii.gz
    """
    nii_root_p = Path(nii_root)
    if not nii_root_p.is_dir():
        raise FileNotFoundError(f"Not found directory: {nii_root}")

    codes = []
    pattern = re.compile(r"^(.+)\.nii\.gz$", re.IGNORECASE)

    for p in nii_root_p.glob("*.nii.gz"):
        m = pattern.match(p.name)
        if m is None:
            continue
        code_str = m.group(1)
        if code_str.isdigit():
            codes.append(int(code_str))

    codes.sort()
    return codes


def find_shifted_curve(subject_code: int, skeleton_dir: str):
    sk_dir = Path(skeleton_dir)
    for ext in ("png", "jpg", "jpeg"):
        p = sk_dir / f"shifted_curve_{subject_code}.{ext}"
        if p.is_file():
            return str(p)
    return None


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def resize_pano_raw_np(pano_raw: np.ndarray, target_h: int = 200, target_w: int = 350) -> np.ndarray:
    """
    pano_raw shape: (H, W)
    저장 목표: height=target_h, width=target_w.

    PIL 이미지 크기로 보면 (W, H) = (target_w, target_h)가 됩니다.
    """
    arr = np.asarray(pano_raw, dtype=np.float32)

    if arr.ndim != 2:
        raise ValueError(f"pano_raw must be 2D, but got shape={arr.shape}")

    if arr.shape == (target_h, target_w):
        return arr.astype(np.float32, copy=False)

    with torch.no_grad():
        x = torch.from_numpy(arr)[None, None].float()  # (1, 1, H, W), CPU
        y = F.interpolate(
            x,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        return y[0, 0].cpu().numpy().astype(np.float32)


def process_one(
    simpx,
    subject_code: int,
    nii_root: str,
    skeleton_dir: str,
    out_root: str,
    clip_max: float,
    q: float,
    batch_z: int,
    invert: bool,
    pano_h: int,
    pano_w: int,
    save_raw: bool,
):
    nii_path = Path(nii_root) / f"{subject_code}.nii.gz"
    if not nii_path.is_file():
        raise FileNotFoundError(f"NII not found: {nii_path}")

    sk_path = find_shifted_curve(subject_code, skeleton_dir)
    if sk_path is None:
        raise FileNotFoundError(
            f"Shifted curve not found for subject {subject_code}: "
            f"{Path(skeleton_dir) / f'shifted_curve_{subject_code}.(png|jpg|jpeg)'}"
        )

    out_dir = Path(out_root) / str(subject_code)
    ensure_dir(out_dir)

    # Load volume -> torch CUDA tensor
    vol_np = nib.load(str(nii_path)).get_fdata(dtype=np.float32)  # (H, W, Z)
    vol = torch.from_numpy(vol_np).to(device=simpx.device, dtype=torch.float32)

    z_mid = vol.shape[2] // 2

    # Centerline + normals
    centerline = simpx.load_centerline(sk_path, vol.shape[0], vol.shape[1])
    normals = simpx.compute_normals(centerline)

    # Debug image
    simpx.save_centerline_debug(
        vol,
        centerline,
        normals,
        z_mid,
        str(out_dir / "debug_centerline_normals.png"),
    )

    base_beta = float(simpx.SIMPX_BETA)

    # 1st pass pano
    pano_raw_1 = simpx.render_pano(vol, centerline, normals, batch_z=batch_z)
    raw_shape_1 = tuple(pano_raw_1.shape)

    # beta도 최종 저장 크기 기준으로 맞추기 위해 1차 결과도 200x350으로 변환
    pano_raw_1 = resize_pano_raw_np(pano_raw_1, target_h=pano_h, target_w=pano_w)

    beta_new, qv = simpx.propose_beta_from_pano(
        pano_raw_1,
        base_beta,
        target_clip=float(clip_max),
        q=float(q),
    )

    # 2nd pass pano with suggested beta
    simpx.SIMPX_BETA = float(beta_new)
    pano_raw = simpx.render_pano(vol, centerline, normals, batch_z=batch_z)
    raw_shape_2 = tuple(pano_raw.shape)

    # 최종 저장 크기: H x W = 400 x 700
    pano_raw = resize_pano_raw_np(pano_raw, target_h=pano_h, target_w=pano_w)

    pano_rgba = simpx.pano_raw_to_uint8_rgba(
        pano_raw,
        clip_max=float(clip_max),
        invert=bool(invert),
    )

    out_png = out_dir / "pano_final.png"
    img = Image.fromarray(pano_rgba, mode="RGBA")
    img.save(str(out_png))

    # 검증: PIL size는 (W, H)
    saved_size = img.size
    if saved_size != (pano_w, pano_h):
        raise RuntimeError(
            f"Saved pano size mismatch: got PIL size={saved_size}, "
            f"expected={(pano_w, pano_h)}"
        )

    if save_raw:
        np.save(str(out_dir / "pano_raw_float32.npy"), pano_raw.astype(np.float32))

    meta = (
        f"subject_code: {subject_code}\n"
        f"nii: {nii_path}\n"
        f"shifted_curve: {sk_path}\n"
        f"volume_shape_H_W_Z: {tuple(vol.shape)}\n"
        f"raw_pano_shape_pass1_before_resize_H_W: {raw_shape_1}\n"
        f"raw_pano_shape_pass2_before_resize_H_W: {raw_shape_2}\n"
        f"final_pano_shape_H_W: {tuple(pano_raw.shape)}\n"
        f"final_png_size_W_H: {saved_size}\n"
        f"clip_max: {clip_max}\n"
        f"q_percentile: {q}\n"
        f"beta_base: {base_beta:.8e}\n"
        f"p{q}: {qv:.8g}\n"
        f"beta_used: {beta_new:.8e}\n"
        f"batch_z: {batch_z}\n"
        f"invert: {invert}\n"
    )
    (out_dir / "meta.txt").write_text(meta, encoding="utf-8")

    # Restore module state
    simpx.SIMPX_BETA = float(base_beta)

    del vol
    torch.cuda.empty_cache()

    print(
        f"[OK] subject={subject_code} | raw_before_resize={raw_shape_2} "
        f"-> final_HxW={tuple(pano_raw.shape)} | PNG_WxH={saved_size} | {out_png}"
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--nii_root",
        default="/home/alphayoung8/log1/oral3d_reproduce/data/cbct_nii",
    )
    ap.add_argument(
        "--skeleton_dir",
        default="/home/alphayoung8/log1/oral3d_reproduce/shifted_curves",
    )
    ap.add_argument(
        "--out_dir",
        default="/home/alphayoung8/log1/oral3d_reproduce/simpx_result_200x350",
    )

    ap.add_argument("--cuda", default="7")
    ap.add_argument("--clip_max", type=float, default=0.08)
    ap.add_argument("--q", type=float, default=99.5)
    ap.add_argument("--batch_z", type=int, default=32)
    ap.add_argument("--invert", action="store_true")

    ap.add_argument("--pano_h", type=int, default=200)
    ap.add_argument("--pano_w", type=int, default=350)
    ap.add_argument("--save_raw", action="store_true")

    ap.add_argument("--only", type=str, default=None, help='e.g. "26" or "26,27,28"')
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)

    args = ap.parse_args()

    if args.cuda is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda)

    # cbct_simpx2.py must be in the same directory or PYTHONPATH.
    import cbct_simpx2 as simpx

    out_root = Path(args.out_dir)
    ensure_dir(out_root)

    if args.only:
        codes = [int(x.strip()) for x in args.only.split(",") if x.strip()]
        codes.sort()
    else:
        codes = list_subject_codes(args.nii_root)

    if args.start is not None:
        codes = [c for c in codes if c >= args.start]
    if args.end is not None:
        codes = [c for c in codes if c <= args.end]

    log_path = out_root / "run_log.txt"
    ok, fail = 0, 0

    with log_path.open("w", encoding="utf-8") as f:
        f.write(f"nii_root={args.nii_root}\n")
        f.write(f"skeleton_dir={args.skeleton_dir}\n")
        f.write(f"out_dir={args.out_dir}\n")
        f.write(f"target_pano_H_W=({args.pano_h}, {args.pano_w})\n")
        f.write(f"num_subjects={len(codes)}\n\n")

        for i, code in enumerate(codes, 1):
            try:
                print(f"[{i}/{len(codes)}] subject={code}")
                process_one(
                    simpx=simpx,
                    subject_code=code,
                    nii_root=args.nii_root,
                    skeleton_dir=args.skeleton_dir,
                    out_root=args.out_dir,
                    clip_max=args.clip_max,
                    q=args.q,
                    batch_z=args.batch_z,
                    invert=args.invert,
                    pano_h=args.pano_h,
                    pano_w=args.pano_w,
                    save_raw=args.save_raw,
                )
                ok += 1
                f.write(f"OK  {code}\n")
                f.flush()
            except Exception as e:
                fail += 1
                print(f"[FAIL] subject={code}: {e}")
                f.write(f"FAIL {code}: {e}\n")
                f.write(traceback.format_exc() + "\n")
                f.flush()

    print(f"DONE. ok={ok}, fail={fail}. log={log_path}")


if __name__ == "__main__":
    main()
