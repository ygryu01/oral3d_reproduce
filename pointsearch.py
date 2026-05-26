import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


# =========================================================
# Settings
# =========================================================
INPUT_DIR = Path("/home/alphayoung8/log1/oral3d_reproduce/axial_skeleton_pred")
OUT_DIR = Path("/home/alphayoung8/log1/oral3d_reproduce/extension_result")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "rightmost_points_ij.csv"
ERROR_CSV = OUT_DIR / "rightmost_points_errors.csv"

THRESHOLD = 127
TIE = "median"   # "median" | "top" | "bottom"


# =========================================================
# Find rightmost white point
# =========================================================
def rightmost_point(binary_img: np.ndarray, threshold: int = 127, tie: str = "median"):
    """
    binary_img:
        2D grayscale image.

    threshold:
        pixel > threshold 를 foreground로 간주.

    tie:
        가장 오른쪽 column에 여러 픽셀이 있을 때 y를 고르는 방식.
        - "top"    : 가장 위쪽 y
        - "bottom" : 가장 아래쪽 y
        - "median" : 중간 y

    return:
        (i, j) = (row, col) = (y, x)
        foreground가 없으면 None
    """
    fg = binary_img > threshold

    ys, xs = np.nonzero(fg)

    if len(xs) == 0:
        return None

    j_max = int(xs.max())
    y_candidates = ys[xs == j_max]

    if tie == "top":
        i = int(y_candidates.min())
    elif tie == "bottom":
        i = int(y_candidates.max())
    elif tie == "median":
        i = int(np.median(y_candidates))
    else:
        raise ValueError(f"Unknown tie option: {tie}")

    return i, j_max


def parse_subject_code(path: Path):
    """
    skeleton_axial_{subject_code}.png 에서 subject_code 추출.
    """
    m = re.match(r"skeleton_axial_(.+)\.png$", path.name, flags=re.IGNORECASE)

    if m is None:
        return None

    return m.group(1)


def sort_key(path: Path):
    code = parse_subject_code(path)

    if code is None:
        return (2, path.name)

    if code.isdigit():
        return (0, int(code))

    return (1, code)


# =========================================================
# Batch run
# =========================================================
files = sorted(INPUT_DIR.glob("skeleton_axial_*.png"), key=sort_key)

if len(files) == 0:
    raise FileNotFoundError(f"No files found: {INPUT_DIR}/skeleton_axial_*.png")

rows = []
errors = []

for path in tqdm(files, desc="finding rightmost points"):
    subject_code = parse_subject_code(path)

    if subject_code is None:
        errors.append({
            "file": str(path),
            "subject_code": "",
            "error": "filename_pattern_mismatch",
        })
        continue

    try:
        img = Image.open(path).convert("L")
        arr = np.asarray(img)

        pt = rightmost_point(arr, threshold=THRESHOLD, tie=TIE)

        if pt is None:
            errors.append({
                "file": str(path),
                "subject_code": subject_code,
                "error": "no_foreground",
            })
            continue

        i, j = pt

        rows.append({
            "subject_code": subject_code,
            "i": i,
            "j": j,
        })

    except Exception as e:
        errors.append({
            "file": str(path),
            "subject_code": subject_code,
            "error": str(e),
        })


df = pd.DataFrame(rows, columns=["subject_code", "i", "j"])
df.to_csv(OUT_CSV, index=False)

print(f"[Done] saved: {OUT_CSV}")
print(f"success={len(rows)}, failed={len(errors)}, total={len(files)}")

if len(errors) > 0:
    err_df = pd.DataFrame(errors)
    err_df.to_csv(ERROR_CSV, index=False)
    print(f"[Errors] saved: {ERROR_CSV}")