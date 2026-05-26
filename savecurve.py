from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


# =========================================================
# Settings
# =========================================================
CSV_PATH = Path("/home/alphayoung8/log1/oral3d_reproduce/extension_result/rightmost_points_ij.csv")

TEMPLATE_CURVE = Path("/home/alphayoung8/log1/oral3d_reproduce/curve_smooth_320.png")

OUT_CURVE_DIR = Path("/home/alphayoung8/log1/oral3d_reproduce/shifted_curves")
OUT_CURVE_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 127
TIE = "median"   # "median" | "top" | "bottom"


# =========================================================
# Utils
# =========================================================
def load_binary_png(path: Path, threshold: int = 127) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img)
    return arr > threshold


def save_binary_png(mask: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = (mask > 0).astype(np.uint8) * 255
    Image.fromarray(out, mode="L").save(out_path)


def rightmost_point(binary_img: np.ndarray, tie: str = "median"):
    """
    return:
        (i, j) = (row, col) = (y, x)
    """
    fg = binary_img > 0
    ys, xs = np.nonzero(fg)

    if len(xs) == 0:
        return None

    j_max = int(xs.max())
    i_candidates = ys[xs == j_max]

    if tie == "top":
        i = int(i_candidates.min())
    elif tie == "bottom":
        i = int(i_candidates.max())
    elif tie == "median":
        i = int(np.median(i_candidates))
    else:
        raise ValueError(f"Unknown tie option: {tie}")

    return i, j_max


def shift_mask(mask: np.ndarray, di: int, dj: int) -> np.ndarray:
    """
    mask를 row 방향 di, col 방향 dj 만큼 이동.

    di > 0: 아래로 이동
    di < 0: 위로 이동
    dj > 0: 오른쪽으로 이동
    dj < 0: 왼쪽으로 이동
    """
    H, W = mask.shape
    out = np.zeros_like(mask, dtype=bool)

    src_i0 = max(0, -di)
    src_i1 = min(H, H - di)
    dst_i0 = max(0, di)
    dst_i1 = min(H, H + di)

    src_j0 = max(0, -dj)
    src_j1 = min(W, W - dj)
    dst_j0 = max(0, dj)
    dst_j1 = min(W, W + dj)

    if src_i0 >= src_i1 or src_j0 >= src_j1:
        return out

    out[dst_i0:dst_i1, dst_j0:dst_j1] = mask[src_i0:src_i1, src_j0:src_j1]

    return out


def normalize_subject_code(x):
    """
    CSV에서 subject_code가 1.0처럼 읽히는 경우 방지.
    """
    if isinstance(x, float) and x.is_integer():
        return str(int(x))

    s = str(x)

    if s.endswith(".0"):
        return s[:-2]

    return s


# =========================================================
# Main
# =========================================================
def main():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    if not TEMPLATE_CURVE.is_file():
        raise FileNotFoundError(f"Template curve not found: {TEMPLATE_CURVE}")

    df = pd.read_csv(CSV_PATH)

    required_cols = {"subject_code", "i", "j"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    template = load_binary_png(TEMPLATE_CURVE, threshold=THRESHOLD)

    template_rightmost = rightmost_point(template, tie=TIE)

    if template_rightmost is None:
        raise ValueError("Template curve has no foreground pixels.")

    temp_i, temp_j = template_rightmost

    print(f"Template curve: {TEMPLATE_CURVE}")
    print(f"Template shape: {template.shape}")
    print(f"Template rightmost point: i={temp_i}, j={temp_j}")
    print(f"CSV: {CSV_PATH}")
    print(f"Number of subjects: {len(df)}")

    rows = []
    errors = []

    for _, r in tqdm(df.iterrows(), total=len(df), desc="shifting curves"):
        subject_code = normalize_subject_code(r["subject_code"])

        try:
            target_i = int(r["i"])
            target_j = int(r["j"])

            # template의 오른쪽 점을 subject의 오른쪽 점으로 맞춤
            di = target_i - temp_i
            dj = target_j - temp_j

            shifted = shift_mask(template, di=di, dj=dj)

            out_curve_path = OUT_CURVE_DIR / f"shifted_curve_{subject_code}.png"
            save_binary_png(shifted, out_curve_path)

            shifted_rightmost = rightmost_point(shifted, tie=TIE)

            rows.append({
                "subject_code": subject_code,
                "target_i": target_i,
                "target_j": target_j,
                "template_i": temp_i,
                "template_j": temp_j,
                "di": di,
                "dj": dj,
                "shifted_rightmost_i": shifted_rightmost[0] if shifted_rightmost is not None else "",
                "shifted_rightmost_j": shifted_rightmost[1] if shifted_rightmost is not None else "",
                "out_curve": str(out_curve_path),
            })

        except Exception as e:
            errors.append({
                "subject_code": subject_code,
                "error": str(e),
            })

    log_csv = OUT_CURVE_DIR / "shift_log.csv"
    pd.DataFrame(rows).to_csv(log_csv, index=False)

    print("\n[Done]")
    print(f"Saved shifted curves: {OUT_CURVE_DIR}")
    print(f"Saved shift log: {log_csv}")
    print(f"success={len(rows)}, errors={len(errors)}, total={len(df)}")

    if len(errors) > 0:
        error_csv = OUT_CURVE_DIR / "shift_errors.csv"
        pd.DataFrame(errors).to_csv(error_csv, index=False)
        print(f"Saved error log: {error_csv}")


if __name__ == "__main__":
    main()