import os
import time
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


def list_subject_codes(cbct_root="/home/alphayoung8/log1/nebla/data/cbct_nii"):
    if not os.path.isdir(cbct_root):
        raise FileNotFoundError(f"Not found directory: {cbct_root}")

    codes = []

    for name in os.listdir(cbct_root):
        if not name.endswith(".nii.gz"):
            continue

        # 예: 1.nii.gz -> 1
        code_str = name[:-7]

        if not code_str.isdigit():
            continue

        codes.append(int(code_str))

    codes.sort()
    return codes


def main():
    cbct_root = "/home/alphayoung8/log1/nebla/data/cbct_nii"
    out_dir = "mip_out"
    os.makedirs(out_dir, exist_ok=True)

    subject_codes = list_subject_codes(cbct_root)
    total = len(subject_codes)

    if total == 0:
        print(f"[WARN] No subjects found under {cbct_root}/{{subject_code}}.nii.gz")
        return

    print(f"[INFO] Found {total} subjects.")
    print(f"[INFO] CBCT root: {cbct_root}")
    print(f"[INFO] Output dir: {out_dir}")

    t0_all = time.time()

    for i, subject_code in enumerate(subject_codes, start=1):
        t0 = time.time()

        nii_path = os.path.join(cbct_root, f"{subject_code}.nii.gz")
        out_png = os.path.join(out_dir, f"mip_axial_{subject_code}.png")
        # out_npy = os.path.join(out_dir, f"mip_axial_{subject_code}.npy")

        try:
            vol = nib.load(nii_path).get_fdata(dtype=np.float32)  # expected: (H, W, Z)

            # 음수 intensity 제거
            vol = np.where(vol > 0, vol, 0)

            # axial MIP: z-axis 방향 projection
            mip_ax = vol.max(axis=2).astype(np.float32)

            # 정량값 보존이 필요하면 사용
            # np.save(out_npy, mip_ax)

            # PNG 저장
            plt.imsave(out_png, mip_ax, cmap="gray", vmin=0, vmax=3000)

            dt = time.time() - t0
            elapsed = time.time() - t0_all
            avg = elapsed / i
            eta = avg * (total - i)

            print(
                f"[{i:4d}/{total}] subject={subject_code} saved={out_png} "
                f"shape={vol.shape} time={dt:.2f}s ETA~{eta/60:.1f}min"
            )

        except Exception as e:
            print(f"[{i:4d}/{total}] subject={subject_code} FAILED: {e}")

    print("[DONE] All subjects processed.")


if __name__ == "__main__":
    main()