# make_oral3d_mat60.py
import os
import csv
import re
import random
from pathlib import Path

import numpy as np
from PIL import Image
import scipy.io as sio


SIMPX_ROOT = Path("/home/alphayoung8/log1/oral3d_reproduce/simpx_result")
GT_ROOT = Path("/home/alphayoung8/log1/oral3d_reproduce/mpr_200x350x60")
OUT_ROOT = Path("/home/alphayoung8/log1/oral3d_reproduce/mat60")

H, W, D = 200, 350, 60


def load_grayscale_png(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return arr


def load_gt_volume(subject_code: str) -> np.ndarray:
    npy_path = GT_ROOT / f"mpr_sigma_{subject_code}_200x350x60.npy"
    png_path = GT_ROOT / f"mpr_sigma_{subject_code}_200x350x60.png"

    if npy_path.exists():
        vol = np.load(npy_path).astype(np.float32)

        if vol.shape == (D, H, W):
            return vol
        if vol.shape == (H, W, D):
            return np.transpose(vol, (2, 0, 1))

        raise ValueError(f"Unexpected npy shape for {npy_path}: {vol.shape}")

    if not png_path.exists():
        raise FileNotFoundError(f"GT not found: {npy_path} or {png_path}")

    arr = load_grayscale_png(png_path)

    # vertical montage: [D*H, W] = [12000, 350]
    if arr.shape == (D * H, W):
        return arr.reshape(D, H, W).astype(np.float32)

    # horizontal montage: [H, D*W] = [200, 21000]
    if arr.shape == (H, D * W):
        return arr.reshape(H, D, W).transpose(1, 0, 2).astype(np.float32)

    raise ValueError(
        f"Cannot interpret GT png as 60x200x350 volume: {png_path}, shape={arr.shape}"
    )


def normalize_volume_to_tanh_range(vol: np.ndarray) -> np.ndarray:
    """
    Generator output is tanh, so target should be approximately [-1, 1].

    Cases:
    - already [-1, 1]: keep
    - [0, 1]&#58; map to [-1, 1]
    - [0, 255] image intensity: map to [-1, 1]
    - HU-like [0, 4000]: use Oral-3D style (x - 2000) / 2000
    """
    vol = vol.astype(np.float32)
    vmin, vmax = float(np.nanmin(vol)), float(np.nanmax(vol))

    if vmin >= -1.1 and vmax <= 1.1:
        return vol

    if vmin >= 0.0 and vmax <= 1.0:
        return vol * 2.0 - 1.0

    if vmin >= 0.0 and vmax <= 255.0:
        return vol / 127.5 - 1.0

    # original Oral-3D convention for density-like values
    return (vol - 2000.0) / 2000.0


def case_id_from_subject(subject_code: str, fallback: int) -> int:
    nums = re.findall(r"\d+", subject_code)
    if nums:
        return int(nums[-1])
    return fallback


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    subject_dirs = sorted([p for p in SIMPX_ROOT.iterdir() if p.is_dir()])
    case_names = []

    for idx, subject_dir in enumerate(subject_dirs, start=1):
        subject_code = subject_dir.name
        pano_path = subject_dir / "pano_final.png"

        if not pano_path.exists():
            print(f"[SKIP] pano not found: {pano_path}")
            continue

        pano = load_grayscale_png(pano_path)
        if pano.shape != (H, W):
            raise ValueError(f"pano must be {(H, W)}, got {pano.shape}: {pano_path}")

        vol = load_gt_volume(subject_code)
        if vol.shape != (D, H, W):
            raise ValueError(f"GT must be {(D, H, W)}, got {vol.shape}: {subject_code}")

        vol = normalize_volume_to_tanh_range(vol)

        case_id = case_id_from_subject(subject_code, idx)
        case_name = f"case_{case_id:03d}"
        out_path = OUT_ROOT / f"{case_name}.mat"

        mat = {
            "Ideal_PX": pano.astype(np.float32),          # [200, 350]
            "MPR": vol.astype(np.float32),                # [60, 200, 350]
            "CBCT": vol.astype(np.float32),               # [60, 200, 350]
            "Case_ID": np.array([[case_id]], np.int32),   # [1]
        }

        sio.savemat(out_path, mat, format="5", do_compression=True)
        case_names.append(case_name)
        print(f"[OK] {subject_code} -> {out_path}")

    if len(case_names) < 3:
        raise RuntimeError(f"Too few cases: {len(case_names)}")

    random.seed(0)
    random.shuffle(case_names)

    n = len(case_names)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)

    train = case_names[:n_train]
    val = case_names[n_train:n_train + n_val]
    test = case_names[n_train + n_val:]

    split_path = OUT_ROOT / "split.csv"
    with open(split_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["train"] + train)
        writer.writerow(["val"] + val)
        writer.writerow(["test"] + test)

    print(f"[DONE] saved {len(case_names)} mat files to {OUT_ROOT}")
    print(f"[DONE] split saved to {split_path}")


if __name__ == "__main__":
    main()