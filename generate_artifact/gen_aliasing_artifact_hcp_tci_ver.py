import os
import cv2
import numpy as np
import argparse

# -----------------------------
# FFT helper (centered)
# -----------------------------
def fft2c(img):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))

def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k)))

# -----------------------------
# k-space undersampling masks
# -----------------------------
def build_mask_1d(shape, axis, R, acs_lines):
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)

    if axis == 'y':
        cy = H // 2
        s = max(0, cy - acs_lines // 2)
        e = min(H, cy + acs_lines // 2)
        mask[s:e, :] = True
        for y in range(H):
            if y < s or y >= e:
                if ((y - cy) % R) == 0:
                    mask[y, :] = True
    else:
        cx = W // 2
        s = max(0, cx - acs_lines // 2)
        e = min(W, cx + acs_lines // 2)
        mask[:, s:e] = True
        for x in range(W):
            if x < s or x >= e:
                if ((x - cx) % R) == 0:
                    mask[:, x] = True
    return mask


def build_mask_2d(shape, Rx, Ry, acs_x, acs_y):
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)

    cy, cx = H // 2, W // 2
    sy = max(0, cy - acs_y // 2)
    ey = min(H, cy + acs_y // 2)
    sx = max(0, cx - acs_x // 2)
    ex = min(W, cx + acs_x // 2)
    mask[sy:ey, sx:ex] = True

    for y in range(H):
        for x in range(W):
            if sy <= y < ey and sx <= x < ex:
                continue
            take_y = ((y - cy) % Ry) == 0
            take_x = ((x - cx) % Rx) == 0
            if take_y and take_x:
                mask[y, x] = True
    return mask

# -----------------------------
# Aliasing simulator per image
# -----------------------------
def process_one_image(file_path_in, file_path_out, sampling, axis,
                      max_R, max_Rx, max_Ry,
                      fixed_r=None, random_r=False,
                      keep_center_ratio=0.10):
    """
    fixed_r: 고정된 R값 (int), 지정 시 모든 slice에 동일한 R 적용
    random_r: True일 때는 [2, max_R] 범위 랜덤
    """

    free_img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
    if free_img is None:
        print(f"Warning: Could not read image {file_path_in}. Skipping.")
        return None

    free_img = free_img.astype(np.float32)
    H, W = free_img.shape

    K_full = fft2c(free_img)

    # ACS 설정
    if sampling == '1d':
        acs_lines = int(round(keep_center_ratio * (H if axis == 'y' else W)))
        acs_lines = max(0, min((H if axis == 'y' else W), acs_lines))
    else:
        acs_y = int(round(keep_center_ratio * H))
        acs_x = int(round(keep_center_ratio * W))
        acs_y = max(0, min(H, acs_y))
        acs_x = max(0, min(W, acs_x))

    # 가속도 결정
    rng = np.random.default_rng()
    if sampling == '1d':
        if fixed_r is not None:
            R = int(fixed_r)
        elif random_r:
            Rmax = int(max(2, max_R))
            R = int(rng.integers(low=2, high=Rmax + 1))
        else:
            R = max_R  # random_r도 fixed_r도 없는 경우 max_R 고정
        mask = build_mask_1d((H, W), axis, R, acs_lines)

    else:  # 2D
        if fixed_r is not None:
            Rx = int(fixed_r)
            Ry = int(fixed_r)
        elif random_r:
            Rx_max = int(max(2, max_Rx))
            Ry_max = int(max(2, max_Ry))
            Rx = int(rng.integers(low=2, high=Rx_max + 1))
            Ry = int(rng.integers(low=2, high=Ry_max + 1))
        else:
            Rx, Ry = max_Rx, max_Ry
        if Rx == 1 and Ry == 1:
            Ry = 2
        mask = build_mask_2d((H, W), Rx, Ry, acs_x, acs_y)

    K_us = np.where(mask, K_full, 0.0)
    I_alias = np.real(ifft2c(K_us))

    # 정규화
    min_val, max_val = float(np.min(I_alias)), float(np.max(I_alias))
    if max_val > min_val:
        img_normalized = (I_alias - min_val) / (max_val - min_val)
    else:
        img_normalized = np.zeros_like(I_alias)
    img_uint8 = (img_normalized * 255).astype(np.uint8)

    os.makedirs(os.path.dirname(file_path_out), exist_ok=True)
    cv2.imwrite(file_path_out, img_uint8)

    return free_img  # 원본 이미지를 반환해 원본 저장 옵션에서 사용


# -----------------------------
# Directory walker
# -----------------------------
def create_aliasing_artifacts(path_free, path_corrupted, sampling, axis,
                              max_R, max_Rx, max_Ry,
                              fixed_r=None, random_r=False,
                              keep_center_ratio=0.10,
                              save_original=False, original_output=None):

    if not os.path.isdir(path_free):
        print(f"오류: 입력 경로 '{path_free}'를 찾을 수 없습니다.")
        return

    os.makedirs(path_corrupted, exist_ok=True)
    if save_original and original_output:
        os.makedirs(original_output, exist_ok=True)

    list_sub = [d for d in os.listdir(path_free) if os.path.isdir(os.path.join(path_free, d))]

    if not list_sub:
        print("서브젝트 폴더가 없습니다. 경로에서 직접 PNG 파일을 처리합니다.")
        list_slice = [f for f in os.listdir(path_free) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free, slice_name)
            file_path_out = os.path.join(path_corrupted, slice_name)

            free_img = process_one_image(
                file_path_in, file_path_out,
                sampling, axis,
                max_R, max_Rx, max_Ry,
                fixed_r=fixed_r, random_r=random_r,
                keep_center_ratio=keep_center_ratio
            )

            if save_original and original_output and free_img is not None:
                out_path = os.path.join(original_output, slice_name)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cv2.imwrite(out_path, free_img.astype(np.uint8))
        return

    # 서브폴더 처리
    for sub_name in list_sub:
        path_free_sub = os.path.join(path_free, sub_name)
        path_corrupted_sub = os.path.join(path_corrupted, sub_name)
        os.makedirs(path_corrupted_sub, exist_ok=True)

        if save_original and original_output:
            path_original_sub = os.path.join(original_output, sub_name)
            os.makedirs(path_original_sub, exist_ok=True)
        else:
            path_original_sub = None

        print(f"Processing subject: {sub_name}")
        list_slice = [f for f in os.listdir(path_free_sub) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free_sub, slice_name)
            file_path_out = os.path.join(path_corrupted_sub, slice_name)

            free_img = process_one_image(
                file_path_in, file_path_out,
                sampling, axis,
                max_R, max_Rx, max_Ry,
                fixed_r=fixed_r, random_r=random_r,
                keep_center_ratio=keep_center_ratio
            )

            if save_original and path_original_sub and free_img is not None:
                out_path = os.path.join(path_original_sub, slice_name)
                cv2.imwrite(out_path, free_img.astype(np.uint8))

    print("Processing complete.")


# -----------------------------
# Main
# -----------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="PNG 이미지에 인공적인 aliasing(wrap-around) 아티팩트를 추가하며, R 값을 랜덤 또는 고정으로 설정할 수 있습니다."
    )

    # 기존 입출력
    parser.add_argument('-i', '--input', type=str, required=True,
                        help="원본(artifact-free) PNG 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True,
                        help="aliasing 아티팩트가 추가된 이미지를 저장할 출력 디렉토리 경로")

    # 원본 저장 관련 플래그
    parser.add_argument('--save-original', action='store_true',
                        help="원본 이미지를 별도로 저장할지 여부 (플래그 지정 시 저장)")
    parser.add_argument('--original-output', type=str, default=None,
                        help="원본 이미지를 저장할 디렉토리 경로")

    # aliasing 시뮬레이션 옵션
    parser.add_argument('--sampling', type=str, choices=['1d', '2d'], default='1d',
                        help="undersampling 차원: '1d'(기본, 임상 시나리오) 또는 '2d'(연구/3D 시나리오)")
    parser.add_argument('--axis', type=str, choices=['y', 'x'], default='y',
                        help="1D undersampling 시 undersample할 축")

    # 가속도 옵션
    parser.add_argument('--max-R', type=int, default=4,
                        help="1D undersampling의 최대 가속도 R (랜덤일 때 상한)")
    parser.add_argument('--max-Rx', type=int, default=4,
                        help="2D undersampling에서 x축 최대 가속도 (랜덤일 때 상한)")
    parser.add_argument('--max-Ry', type=int, default=4,
                        help="2D undersampling에서 y축 최대 가속도 (랜덤일 때 상한)")

    # R 값 선택 방식
    parser.add_argument('--random-r', action='store_true',
                        help="True이면 [2, max_R] 범위에서 랜덤 R 적용")
    parser.add_argument('--fixed-r', type=int, default=None,
                        help="고정된 R 값 적용 (이 옵션을 주면 모든 slice에 동일한 R 적용)")

    parser.add_argument('--keep-center', type=float, default=0.10,
                        help="k-space 중심부(저주파) fully-sampled 비율(0~1)")

    args = parser.parse_args()

    # random-r과 fixed-r 동시 사용 방지
    if args.random_r and args.fixed_r is not None:
        raise ValueError("`--random-r`와 `--fixed-r`는 동시에 사용할 수 없습니다. 둘 중 하나만 지정하세요.")

    create_aliasing_artifacts(
        args.input,
        args.output,
        sampling=args.sampling,
        axis=args.axis,
        max_R=args.max_R,
        max_Rx=args.max_Rx,
        max_Ry=args.max_Ry,
        fixed_r=args.fixed_r,
        random_r=args.random_r,
        keep_center_ratio=args.keep_center,
        save_original=args.save_original,
        original_output=args.original_output
    )

"""
| 옵션명                    | 기본값   | 타입 / 선택지          | 설명                                                                                                                   |
| ----------------------- | ------- | ----------------    | -------------------------------------------------------------------------------------------------------------------- |
| **`-i`, `--input`**     | (필수)   | `str` (디렉토리 경로)  | **원본(artifact-free) PNG 이미지**가 있는 입력 디렉토리 경로                                                                         |
| **`-o`, `--output`**    | (필수)   | `str` (디렉토리 경로)  | **aliasing 아티팩트가 추가된 이미지를 저장**할 출력 디렉토리 경로                                                                           |
| **`--save-original`**   | `False` | `flag` (boolean)   | 지정 시 **원본 이미지를 별도로 저장**함. 지정하지 않으면 저장하지 않음                                                                           |
| **`--original-output`** | `None`  | `str` (디렉토리 경로)  | `--save-original` 사용 시 **원본 이미지를 저장할 디렉토리 경로**                                                                       |
| **`--sampling`**        | `'1d'`  | `['1d', '2d']`     | **undersampling 차원** 선택<br>• `'1d'` → 임상 시뮬레이션 (주로 phase-encoding 한 축)<br>• `'2d'` → 연구/3D 시뮬레이션 (양축 모두 undersample) |
| **`--axis`**            | `'y'`   | `['y', 'x']`       | **1D undersampling**일 때 undersampling할 축<br>• `'y'` → phase-encoding 방향<br>• `'x'` → frequency 방향 (특수 실험용)           |
| **`--max-R`**           | `4`     | `int ≥ 2`          | **1D undersampling**의 **최대 가속도 R**.<br>실제 R은 `[2, max-R]` 범위에서 **랜덤 선택** → 값이 클수록 aliasing이 심해짐                      |
| **`--max-Rx`**          | `4`     | `int ≥ 2`          | **2D undersampling**의 **x축 최대 가속도**.<br>실제 `Rx`는 `[2, max-Rx]` 범위에서 랜덤 선택                                            |
| **`--max-Ry`**          | `4`     | `int ≥ 2`          | **2D undersampling**의 **y축 최대 가속도**.<br>실제 `Ry`는 `[2, max-Ry]` 범위에서 랜덤 선택                                            |
| **`--keep-center`**     | `0.10`  | `float (0~1)`      | **k-space 중심부(저주파) fully-sampled 비율** (ACS 영역)<br>0.10 → 전체 라인/픽셀 중 10%를 중심부에서 완전 보존                                 |

사용 예시
---------
# 1) 임상에 가까운 1D(y축) aliasing, 최대 R=4, ACS 10%
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y \
  --sampling 1d --axis y --max-R 4 --keep-center 0.10

# 2) 2D aliasing (x,y 모두), 최대 Rx=6, Ry=4, ACS 8%
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_2d \
  --sampling 2d --max-Rx 6 --max-Ry 4 --keep-center 0.08
  
# 1) aliasing + 원본 저장
python gen_alias_artifact.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_outputs \
  --save-original \
  --original-output generate_artifact/original_images \
  --sampling 1d --axis y --max-R 4 --keep-center 0.10

# 2) aliasing만 저장 (원본은 저장하지 않음)
python gen_alias_artifact.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_outputs_only \
  --sampling 2d --max-Rx 6 --max-Ry 4 --keep-center 0.08
  
=======================================================================  

# fixed R - low R
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_fixed_low_R \
  --sampling 1d --axis y --fixed-r 4 \
  --keep-center 0.10

# fixed R - mid R
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_fixed_mid_R \
  --sampling 1d --axis y --fixed-r 6 \
  --keep-center 0.10 
  
# fixed R - high R
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_fixed_high_R \
  --sampling 1d --axis y --fixed-r 8 \
  --keep-center 0.10 
  
# fixed R - low KC (Keep Center ratio)
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_high_keep_center_low \
  --sampling 1d --axis y --fixed-r 3 \
  --keep-center 0.01
  
# fixed R - mid KC (Keep Center ratio)
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_high_keep_center_mid \
  --sampling 1d --axis y --fixed-r 3 \
  --keep-center 0.10

# fixed R - high KC (Keep Center ratio)
python generate_artifact/gen_aliasing_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/alias_artifact_1d_y_high_keep_center_high \
  --sampling 1d --axis y --fixed-r 3 \
  --keep-center 0.30
"""
