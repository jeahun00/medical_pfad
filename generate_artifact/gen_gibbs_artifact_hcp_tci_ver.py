import os
import cv2
import numpy as np
import argparse

# -----------------------------
# FFT helper (centered)
# -----------------------------
def fft2c(img):
    """Centered 2D Fast Fourier Transform"""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))

def ifft2c(k):
    """Centered 2D Inverse Fast Fourier Transform"""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k)))

# -----------------------------
# k-space masks for Gibbs ringing
# -----------------------------
def build_gibbs_mask_2d(shape, cutoff_ratio):
    """
    k-space의 양 축(2D) 외곽을 잘라내는 사각형 low-pass filter 마스크를 생성합니다.
    """
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)

    keep_h = int(H * (1.0 - cutoff_ratio))
    keep_w = int(W * (1.0 - cutoff_ratio))

    cy, cx = H // 2, W // 2
    sy = max(0, cy - keep_h // 2)
    ey = sy + keep_h
    sx = max(0, cx - keep_w // 2)
    ex = sx + keep_w

    mask[sy:ey, sx:ex] = True
    return mask

def build_gibbs_mask_1d(shape, cutoff_ratio, axis='y'):
    """
    k-space의 특정 축(1D) 외곽을 잘라내어 더 현실적인 Gibbs ringing을 유발하는 마스크를 생성합니다.
    """
    H, W = shape
    mask = np.zeros(shape, dtype=bool)

    if axis == 'y':
        # Y축 (일반적인 Phase-encode 방향)으로만 truncation
        keep_h = int(H * (1.0 - cutoff_ratio))
        cy = H // 2
        sy = max(0, cy - keep_h // 2)
        ey = sy + keep_h
        mask[sy:ey, :] = True  # 모든 kx에 대해 ky 중앙 영역만 보존
    elif axis == 'x':
        # X축 (Frequency-encode 방향)으로만 truncation
        keep_w = int(W * (1.0 - cutoff_ratio))
        cx = W // 2
        sx = max(0, cx - keep_w // 2)
        ex = sx + keep_w
        mask[:, sx:ex] = True  # 모든 ky에 대해 kx 중앙 영역만 보존
    else:
        raise ValueError("Axis must be 'x' or 'y'")
        
    return mask

# -----------------------------
# Gibbs artifact simulator per image
# -----------------------------
def process_one_image(file_path_in, file_path_out,
                      max_cutoff, fixed_cutoff=None, random_cutoff=False,
                      mode='2d', axis='y'):
    """
    하나의 이미지에 대해 Gibbs ringing artifact를 시뮬레이션하고 저장합니다.
    """
    free_img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
    if free_img is None:
        print(f"Warning: Could not read image {file_path_in}. Skipping.")
        return None

    free_img = free_img.astype(np.float32)
    H, W = free_img.shape

    # 1. 이미지를 k-space로 변환
    K_full = fft2c(free_img)

    # 2. Cutoff 비율 결정
    rng = np.random.default_rng()
    if fixed_cutoff is not None:
        cutoff_ratio = fixed_cutoff
    elif random_cutoff:
        cutoff_ratio = rng.uniform(low=0.1, high=max_cutoff)
    else:
        cutoff_ratio = max_cutoff

    # 3. 선택된 모드에 따라 Gibbs artifact 마스크 생성
    if mode == '1d':
        mask = build_gibbs_mask_1d((H, W), cutoff_ratio, axis=axis)
    else: # mode == '2d'
        mask = build_gibbs_mask_2d((H, W), cutoff_ratio)

    # 4. 마스크를 적용하여 고주파 성분 제거 (Truncation)
    K_truncated = np.where(mask, K_full, 0.0)

    # 5. 다시 이미지 공간으로 변환
    I_gibbs = np.real(ifft2c(K_truncated))

    # 6. 정규화 및 8-bit 이미지로 저장
    min_val, max_val = float(np.min(I_gibbs)), float(np.max(I_gibbs))
    if max_val > min_val:
        img_normalized = (I_gibbs - min_val) / (max_val - min_val)
    else:
        img_normalized = np.zeros_like(I_gibbs)
    img_uint8 = (img_normalized * 255).astype(np.uint8)

    os.makedirs(os.path.dirname(file_path_out), exist_ok=True)
    cv2.imwrite(file_path_out, img_uint8)

    return free_img  # 원본 이미지 반환

# -----------------------------
# Directory walker
# -----------------------------
def create_gibbs_artifacts(path_free, path_corrupted,
                           max_cutoff, fixed_cutoff=None, random_cutoff=False,
                           mode='2d', axis='y',
                           save_original=False, original_output=None):
    """
    디렉토리 내 모든 이미지에 대해 Gibbs artifact를 생성합니다.
    """
    if not os.path.isdir(path_free):
        print(f"Error: Input directory '{path_free}' not found.")
        return

    os.makedirs(path_corrupted, exist_ok=True)
    if save_original and original_output:
        os.makedirs(original_output, exist_ok=True)

    # 입력 경로에 서브폴더가 있는지 확인
    list_sub = [d for d in os.listdir(path_free) if os.path.isdir(os.path.join(path_free, d))]

    if not list_sub:
        print("No subject folders found. Processing PNG files directly from the input path.")
        list_slice = [f for f in os.listdir(path_free) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free, slice_name)
            file_path_out = os.path.join(path_corrupted, slice_name)

            free_img = process_one_image(
                file_path_in, file_path_out,
                max_cutoff=max_cutoff, fixed_cutoff=fixed_cutoff, random_cutoff=random_cutoff,
                mode=mode, axis=axis
            )

            if save_original and original_output and free_img is not None:
                out_path = os.path.join(original_output, slice_name)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cv2.imwrite(out_path, free_img.astype(np.uint8))
        return

    # 서브폴더가 있는 경우 처리
    for sub_name in list_sub:
        path_free_sub = os.path.join(path_free, sub_name)
        path_corrupted_sub = os.path.join(path_corrupted, sub_name)
        os.makedirs(path_corrupted_sub, exist_ok=True)

        path_original_sub = None
        if save_original and original_output:
            path_original_sub = os.path.join(original_output, sub_name)
            os.makedirs(path_original_sub, exist_ok=True)

        print(f"Processing subject: {sub_name}")
        list_slice = [f for f in os.listdir(path_free_sub) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free_sub, slice_name)
            file_path_out = os.path.join(path_corrupted_sub, slice_name)

            free_img = process_one_image(
                file_path_in, file_path_out,
                max_cutoff=max_cutoff, fixed_cutoff=fixed_cutoff, random_cutoff=random_cutoff,
                mode=mode, axis=axis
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
        description="PNG 이미지에 인공적인 Gibbs ringing 아티팩트를 추가합니다. 1D(MRI-like) 또는 2D 모드를 선택할 수 있습니다."
    )

    # 입출력 인자
    parser.add_argument('-i', '--input', type=str, required=True, help="원본 PNG 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True, help="아티팩트가 추가된 이미지를 저장할 출력 디렉토리 경로")

    # 원본 저장 관련 인자
    parser.add_argument('--save-original', action='store_true', help="지정 시 원본 이미지를 별도 디렉토리에 저장합니다.")
    parser.add_argument('--original-output', type=str, default=None, help="--save-original 사용 시 원본 이미지를 저장할 경로")

    # Gibbs artifact 제어 인자
    parser.add_argument('--mode', type=str, choices=['1d', '2d'], default='2d', help="아티팩트 시뮬레이션 모드: '1d'(MRI-like) 또는 '2d'(기본값)")
    parser.add_argument('--axis', type=str, choices=['x', 'y'], default='y', help="1d 모드에서 truncation을 적용할 축 (기본값: 'y', Phase-encode 방향)")
    
    parser.add_argument('--max-cutoff', type=float, default=0.5, help="랜덤 모드에서 k-space를 잘라낼 최대 비율(상한값). (기본값: 0.5)")
    parser.add_argument('--random-cutoff', action='store_true', help="지정 시 [0.1, max-cutoff] 범위에서 랜덤 비율로 k-space를 잘라냅니다.")
    parser.add_argument('--fixed-cutoff', type=float, default=None, help="고정된 비율로 k-space를 잘라냅니다.")

    args = parser.parse_args()

    # 예외 처리
    if args.random_cutoff and args.fixed_cutoff is not None:
        raise ValueError("`--random-cutoff`와 `--fixed-cutoff`는 동시에 사용할 수 없습니다.")
    if args.max_cutoff < 0.0 or args.max_cutoff > 1.0:
        raise ValueError("`--max-cutoff` 값은 0.0과 1.0 사이여야 합니다.")
    if args.fixed_cutoff is not None and (args.fixed_cutoff < 0.0 or args.fixed_cutoff > 1.0):
        raise ValueError("`--fixed-cutoff` 값은 0.0과 1.0 사이여야 합니다.")

    create_gibbs_artifacts(
        args.input,
        args.output,
        max_cutoff=args.max_cutoff,
        fixed_cutoff=args.fixed_cutoff,
        random_cutoff=args.random_cutoff,
        mode=args.mode,
        axis=args.axis,
        save_original=args.save_original,
        original_output=args.original_output
    )

"""
Fixed cutoff - low
python generate_artifact/gen_gibbs_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/gibbs_artifact_fixed_low \
  --mode 1d --axis y \
  --fixed-cutoff 0.1

Fixed cutoff - mid
python generate_artifact/gen_gibbs_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/gibbs_artifact_fixed_mid \
  --mode 1d --axis y \
  --fixed-cutoff 0.4

Fixed cutoff - low
python generate_artifact/gen_gibbs_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/gibbs_artifact_fixed_high \
  --mode 1d --axis y \
  --fixed-cutoff 0.7



Random cutoff
python generate_artifact/gen_gibbs_artifact_hcp_tci_ver.py \
  -i /path/to/original_images \
  -o /path/to/gibbs_artifacts \
  --random-cutoff \
  --max-cutoff 0.6

"""