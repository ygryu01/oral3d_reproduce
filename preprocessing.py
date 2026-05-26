import os
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def get_resample_modes():
    try:
        bilinear = Image.Resampling.BILINEAR
        nearest = Image.Resampling.NEAREST
    except AttributeError:
        bilinear = Image.BILINEAR
        nearest = Image.NEAREST

    return bilinear, nearest


def extract_subject_code(filename):
    """
    파일명에서 subject_code를 추출합니다.

    예:
    mip_axial_1.png -> 1
    mask_axial_1.png -> 1
    1.png -> 1
    """
    stem = Path(filename).stem
    nums = re.findall(r"\d+", stem)

    if len(nums) == 0:
        return None

    return int(nums[-1])


def collect_png_by_code(root_dir):
    """
    root_dir 아래의 png 파일을 subject_code 기준으로 수집합니다.
    """
    root_dir = Path(root_dir)

    if not root_dir.is_dir():
        raise FileNotFoundError(f"Not found directory: {root_dir}")

    file_dict = {}

    for path in root_dir.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            continue

        code = extract_subject_code(path.name)

        if code is None:
            continue

        file_dict[code] = path

    return file_dict


def preprocess_mip_image(in_path, out_path, size=(320, 320)):
    """
    MIP input image를 U-Net 입력 형식으로 저장합니다.

    출력:
    - 320 x 320
    - grayscale L
    - uint8
    - 0~255
    """
    bilinear, _ = get_resample_modes()

    img = Image.open(in_path).convert("L")
    img = img.resize(size, resample=bilinear)

    arr = np.asarray(img)

    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    out_img = Image.fromarray(arr, mode="L")
    out_img.save(out_path)


def preprocess_mask_image(in_path, out_path, size=(320, 320), threshold=127):
    """
    mask GT를 U-Net binary mask 형식으로 저장합니다.

    출력:
    - 320 x 320
    - grayscale L
    - uint8
    - 값은 0 또는 255
    """
    _, nearest = get_resample_modes()

    mask = Image.open(in_path).convert("L")
    mask = mask.resize(size, resample=nearest)

    mask_arr = np.asarray(mask)

    # binary mask로 강제 변환
    mask_bin = np.where(mask_arr > threshold, 255, 0).astype(np.uint8)

    out_mask = Image.fromarray(mask_bin, mode="L")
    out_mask.save(out_path)


def inspect_pair(img_path, mask_path):
    img = Image.open(img_path)
    mask = Image.open(mask_path)

    img_arr = np.asarray(img)
    mask_arr = np.asarray(mask)

    print("[CHECK]")
    print(f"  image path : {img_path}")
    print(f"  image size : {img.size}")
    print(f"  image mode : {img.mode}")
    print(f"  image dtype: {img_arr.dtype}")
    print(f"  image min/max: {img_arr.min()} / {img_arr.max()}")

    print(f"  mask path  : {mask_path}")
    print(f"  mask size  : {mask.size}")
    print(f"  mask mode  : {mask.mode}")
    print(f"  mask dtype : {mask_arr.dtype}")
    print(f"  mask unique: {np.unique(mask_arr)}")


def main():
    # 입력 경로
    mip_root = Path("/home/alphayoung8/log1/nebla/axial_mip")
    mask_root = Path("/home/alphayoung8/log1/nebla/mip_mask")

    # 원본 학습 코드가 읽는 출력 경로
    out_img_root = Path("./unet_train/imgs")
    out_mask_root = Path("./unet_train/masks")

    # 출력 크기
    target_size = (320, 320)

    # 기존 data2를 새로 만들고 싶으면 True
    clean_output = True

    if clean_output:
        if out_img_root.exists():
            shutil.rmtree(out_img_root)
        if out_mask_root.exists():
            shutil.rmtree(out_mask_root)

    out_img_root.mkdir(parents=True, exist_ok=True)
    out_mask_root.mkdir(parents=True, exist_ok=True)

    mip_files = collect_png_by_code(mip_root)
    mask_files = collect_png_by_code(mask_root)

    common_codes = sorted(set(mip_files.keys()) & set(mask_files.keys()))

    if len(common_codes) == 0:
        print("[ERROR] No matched MIP-mask pairs found.")
        print(f"  mip_root : {mip_root}")
        print(f"  mask_root: {mask_root}")
        return

    print(f"[INFO] Found {len(mip_files)} MIP images.")
    print(f"[INFO] Found {len(mask_files)} mask images.")
    print(f"[INFO] Matched {len(common_codes)} pairs.")

    for i, code in enumerate(common_codes, start=1):
        in_mip = mip_files[code]
        in_mask = mask_files[code]

        out_img = out_img_root / f"{code}.png"
        out_mask = out_mask_root / f"{code}.png"

        try:
            preprocess_mip_image(
                in_path=in_mip,
                out_path=out_img,
                size=target_size,
            )

            preprocess_mask_image(
                in_path=in_mask,
                out_path=out_mask,
                size=target_size,
                threshold=127,
            )

            print(f"[{i:4d}/{len(common_codes)}] subject={code} saved")

        except Exception as e:
            print(f"[{i:4d}/{len(common_codes)}] subject={code} FAILED: {e}")

    # 첫 번째 pair 형식 확인
    first_code = common_codes[0]
    inspect_pair(
        img_path=out_img_root / f"{first_code}.png",
        mask_path=out_mask_root / f"{first_code}.png",
    )

    print("[DONE] Dataset prepared.")
    print(f"  images: {out_img_root}")
    print(f"  masks : {out_mask_root}")


if __name__ == "__main__":
    main()