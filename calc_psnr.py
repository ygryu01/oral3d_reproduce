import argparse
import itertools
import numpy as np
import nibabel as nib


def load_volume(path, squeeze=False):
    """
    Load .npy, .nii, .nii.gz volume as float32 numpy array.
    """
    path_lower = path.lower()

    if path_lower.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
        arr = np.asarray(arr, dtype=np.float32)

    elif path_lower.endswith(".nii") or path_lower.endswith(".nii.gz"):
        nii = nib.load(path)
        arr = nii.get_fdata(dtype=np.float32)

    else:
        raise ValueError(
            f"Unsupported file format: {path}. "
            "Use .npy, .nii, or .nii.gz"
        )

    if squeeze:
        arr = np.squeeze(arr)

    return arr


def try_match_shape(pred, target):
    """
    pred의 축 순서를 바꿔서 target.shape와 맞출 수 있으면 transpose해서 반환.
    예:
      pred:   [200, 350, 60]
      target: [60, 200, 350]
      -> pred.transpose(2,0,1)
    """
    if pred.shape == target.shape:
        return pred, None

    if pred.ndim != target.ndim:
        return pred, None

    ndim = pred.ndim
    for perm in itertools.permutations(range(ndim)):
        p = np.transpose(pred, perm)
        if p.shape == target.shape:
            return p, perm

    return pred, None


def calc_psnr(pred, target, data_range):
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    mse = np.mean((pred - target) ** 2)

    if mse == 0:
        return float("inf"), mse

    psnr = 20.0 * np.log10(float(data_range)) - 10.0 * np.log10(mse)
    return psnr, mse


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pred", type=str, required=True)
    parser.add_argument("--target", type=str, required=True)

    parser.add_argument(
        "--data_range",
        type=float,
        default=None,
        help=(
            "PSNR data range. "
            "예: [0,1]이면 1, [-1,1]이면 2, [0,4000]이면 4000. "
            "지정하지 않으면 target.max()-target.min() 사용."
        ),
    )

    parser.add_argument(
        "--try_permute",
        action="store_true",
        help="shape가 다를 때 pred의 축 permutation을 시도합니다.",
    )

    parser.add_argument(
        "--mask_nonzero_target",
        action="store_true",
        help="target이 0이 아닌 voxel에서만 PSNR 계산.",
    )

    parser.add_argument(
        "--squeeze",
        action="store_true",
        help="singleton dimension이 있으면 제거합니다. 예: [1,60,200,350] -> [60,200,350]",
    )

    args = parser.parse_args()

    pred = load_volume(args.pred, squeeze=args.squeeze)
    target = load_volume(args.target, squeeze=args.squeeze)

    print("[pred]")
    print("  path :", args.pred)
    print("  shape:", pred.shape)
    print("  min/max:", float(pred.min()), float(pred.max()))

    print("[target]")
    print("  path :", args.target)
    print("  shape:", target.shape)
    print("  min/max:", float(target.min()), float(target.max()))

    if pred.shape != target.shape:
        if args.try_permute:
            pred2, perm = try_match_shape(pred, target)

            if perm is None:
                raise ValueError(
                    f"Shape mismatch and no valid permutation found: "
                    f"pred={pred.shape}, target={target.shape}"
                )

            pred = pred2
            print(f"[info] pred transposed with perm={perm}")
            print(f"[info] new pred shape={pred.shape}")

        else:
            raise ValueError(
                f"Shape mismatch: pred={pred.shape}, target={target.shape}. "
                f"Use --try_permute if this is only an axis-order issue."
            )

    if args.mask_nonzero_target:
        mask = target != 0
        n = int(mask.sum())

        if n == 0:
            raise ValueError("target nonzero mask is empty.")

        pred_eval = pred[mask]
        target_eval = target[mask]
        print(f"[mask] using target != 0 voxels: {n}")
    else:
        pred_eval = pred
        target_eval = target

    if args.data_range is None:
        data_range = float(target_eval.max() - target_eval.min())
        if data_range <= 0:
            raise ValueError("Invalid data_range from target. Set --data_range manually.")
        print(f"[info] data_range auto = target.max - target.min = {data_range}")
    else:
        data_range = float(args.data_range)
        print(f"[info] data_range = {data_range}")

    psnr, mse = calc_psnr(pred_eval, target_eval, data_range)

    print()
    print("========== Result ==========")
    print(f"MSE : {mse:.8f}")
    print(f"PSNR: {psnr:.4f} dB")


if __name__ == "__main__":
    main()