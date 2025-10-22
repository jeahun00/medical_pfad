import os
import cv2
import numpy as np
import argparse

# -----------------------------
# PVE helper
# -----------------------------
def _interp(v, lo, hi):
    """Linear interpolation: v in [0,1] -> [lo,hi]"""
    return lo + v * (hi - lo)

def gaussian_psf_kernel(ksize_yx=(21, 21), sigma_yx=(1.2, 1.2), axis='iso'):
    """
    2D 가우시안 PSF 커널 생성.
    axis == 'x' or 'y' 인 경우 해당 축 sigma를 더 크게 줄 수 있음(외부에서 이미 제어).
    """
    ky, kx = ksize_yx
    y = np.arange(ky) - ky // 2
    x = np.arange(kx) - kx // 2
    X, Y = np.meshgrid(x, y)
    sy, sx = sigma_yx
    psf = np.exp(-0.5 * ((Y / (sy + 1e-8)) ** 2 + (X / (sx + 1e-8)) ** 2))
    s = psf.sum()
    if s > 0:
        psf /= s
    return psf.astype(np.float32)

def apply_pve_2d(img_float01, strength,
                 axis='iso',
                 max_sigma=2.0,
                 max_down_factor=4,
                 ksize_yx=(21, 21)):
    """
    PVE 시뮬레이션:
      1) 가우시안 PSF로 블러(시스템 퍼짐)
      2) 평균 다운샘플링(보폭: strength에 따라 1~max_down_factor)
      3) 원해상도로 업샘플(보간) → voxel 평균 효과

    Args:
        img_float01: float32 [0,1], HxW
        strength: [0,1], PVE 강도
        axis: 'iso' | 'x' | 'y'  (anisotropy 제어)
        max_sigma: strength=1일 때 축별 최대 sigma
        max_down_factor: strength=1일 때 평균 다운샘플링 최대 배수
        ksize_yx: 가우시안 커널 크기
    """
    H, W = img_float01.shape

    # 1) sigma 결정(축별 anisotropy 반영)
    # base sigma를 strength에 선형 매핑 (0 -> ~0.4, 1 -> max_sigma)
    base_sigma = _interp(max(0.0, min(1.0, strength)), 0.4, max_sigma)

    if axis == 'y':
        sigma_y, sigma_x = base_sigma * 1.5, base_sigma * 0.75
    elif axis == 'x':
        sigma_y, sigma_x = base_sigma * 0.75, base_sigma * 1.5
    else:  # 'iso'
        sigma_y, sigma_x = base_sigma, base_sigma

    psf = gaussian_psf_kernel(ksize_yx=ksize_yx, sigma_yx=(sigma_y, sigma_x), axis=axis)

    # 2) PSF로 컨벌루션(퍼짐)
    blurred = cv2.filter2D(img_float01, -1, psf, borderType=cv2.BORDER_REFLECT)

    # 3) 평균 다운샘플링 팩터 결정 (>=1)
    #   strength 0 -> ~1.0, strength 1 -> max_down_factor
    down_f = _interp(strength, 1.0, float(max_down_factor))

    # factor를 별도로 y/x 축에 다르게 적용하여 anisotropy 강화 가능
    if axis == 'y':
        down_fy = down_f
        down_fx = _interp(strength, 1.0, max(1.0, max_down_factor * 0.6))
    elif axis == 'x':
        down_fy = _interp(strength, 1.0, max(1.0, max_down_factor * 0.6))
        down_fx = down_f
    else:
        down_fy = down_f
        down_fx = down_f

    # 실수 배수도 대응: 평균 pooling을 근사하기 위해
    # 한 번 더 부드럽게 스케일다운(리사이즈) 후 업샘플
    # (정확한 box-integration이 필요하면 적분 기반 구현 가능)
    target_h = max(1, int(round(H / down_fy)))
    target_w = max(1, int(round(W / down_fx)))

    # 먼저 고해상도에서 한 번 더 부드럽게(anti-alias) blur를 준 뒤
    # area interpolation으로 다운샘플하면 평균 pooling 근사
    # 이미 blurred라 추가 blur는 생략 가능; 필요하면 아래 주석 해제
    # blurred = cv2.GaussianBlur(blurred, (0,0), sigmaX=0.3*(down_fx-1)+0.8, sigmaY=0.3*(down_fy-1)+0.8)

    down = cv2.resize(blurred, (target_w, target_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (W, H), interpolation=cv2.INTER_LINEAR)

    # 클리핑
    up = np.clip(up, 0.0, 1.0).astype(np.float32)
    return up

# -----------------------------
# PVE simulator per image
# -----------------------------
def process_one_image_pve(file_path_in, file_path_out,
                          pve_strength_max, pve_strength_fixed=None, pve_strength_random=False,
                          axis='iso', max_sigma=2.0, max_down=4, ksize=21):
    """
    하나의 이미지에 대해 Partial Volume Artifact를 시뮬레이션하고 저장합니다.
    """
    img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Could not read image {file_path_in}. Skipping.")
        return None

    img_f = img.astype(np.float32) / 255.0

    rng = np.random.default_rng()
    if pve_strength_fixed is not None:
        strength = float(pve_strength_fixed)
    elif pve_strength_random:
        # 0.1 ~ max 사이 랜덤 (너무 약한 0 부근 회피)
        lo = 0.1
        hi = float(pve_strength_max)
        if hi < lo:
            hi = lo
        strength = rng.uniform(low=lo, high=hi)
    else:
        strength = float(pve_strength_max)

    # 안전범위
    strength = max(0.0, min(1.0, strength))

    # PVE 적용
    out_f = apply_pve_2d(
        img_float01=img_f,
        strength=strength,
        axis=axis,
        max_sigma=max_sigma,
        max_down_factor=max_down,
        ksize_yx=(ksize, ksize)
    )

    # 저장
    out_u8 = (out_f * 255.0 + 0.5).astype(np.uint8)
    os.makedirs(os.path.dirname(file_path_out), exist_ok=True)
    cv2.imwrite(file_path_out, out_u8)

    return img  # 원본 반환(옵션 저장용)

# -----------------------------
# Directory walker
# -----------------------------
def create_pve_artifacts(path_free, path_corrupted,
                         pve_strength_max, pve_strength_fixed=None, pve_strength_random=False,
                         axis='iso', max_sigma=2.0, max_down=4, ksize=21,
                         save_original=False, original_output=None):
    """
    디렉토리 내 모든 PNG에 대해 Partial Volume Artifact를 생성합니다.
    """
    if not os.path.isdir(path_free):
        print(f"Error: Input directory '{path_free}' not found.")
        return

    os.makedirs(path_corrupted, exist_ok=True)
    if save_original and original_output:
        os.makedirs(original_output, exist_ok=True)

    list_sub = [d for d in os.listdir(path_free) if os.path.isdir(os.path.join(path_free, d))]

    if not list_sub:
        print("No subject folders found. Processing PNG files directly from the input path.")
        list_slice = [f for f in os.listdir(path_free) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free, slice_name)
            file_path_out = os.path.join(path_corrupted, slice_name)

            free_img = process_one_image_pve(
                file_path_in, file_path_out,
                pve_strength_max=pve_strength_max,
                pve_strength_fixed=pve_strength_fixed,
                pve_strength_random=pve_strength_random,
                axis=axis, max_sigma=max_sigma, max_down=max_down, ksize=ksize
            )

            if save_original and original_output and free_img is not None:
                out_path = os.path.join(original_output, slice_name)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cv2.imwrite(out_path, free_img.astype(np.uint8))
        return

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

            free_img = process_one_image_pve(
                file_path_in, file_path_out,
                pve_strength_max=pve_strength_max,
                pve_strength_fixed=pve_strength_fixed,
                pve_strength_random=pve_strength_random,
                axis=axis, max_sigma=max_sigma, max_down=max_down, ksize=ksize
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
        description="PNG 이미지에 Partial Volume Artifact(PVE)를 인공적으로 추가합니다. PSF 퍼짐 + 평균 다운샘플링으로 voxel 혼합을 모사합니다."
    )

    # 입출력 인자
    parser.add_argument('-i', '--input', type=str, required=True,
                        help="원본 PNG 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True,
                        help="PVE가 추가된 이미지를 저장할 출력 디렉토리 경로")

    # 원본 저장 관련 인자
    parser.add_argument('--save-original', action='store_true',
                        help="지정 시 원본 이미지를 별도 디렉토리에 저장합니다.")
    parser.add_argument('--original-output', type=str, default=None,
                        help="--save-original 사용 시 원본 이미지를 저장할 경로")

    # PVE 강도 제어 인자 (random / fixed; 동시 사용 불가)
    parser.add_argument('--pve-strength-max', type=float, default=0.6,
                        help="랜덤 모드에서 PVE 강도의 상한(0~1). 기본값: 0.6")
    parser.add_argument('--pve-strength-random', action='store_true',
                        help="지정 시 [0.1, pve-strength-max] 범위에서 랜덤 강도를 적용합니다.")
    parser.add_argument('--pve-strength-fixed', type=float, default=None,
                        help="고정된 PVE 강도(0~1). 지정 시 모든 이미지에 동일 강도 적용.")

    # PVE 물리 파라미터 상한 (강도 -> 내부 파라미터로 매핑)
    parser.add_argument('--axis', type=str, choices=['iso', 'x', 'y'], default='iso',
                        help="PVE anisotropy 축. 'y'는 y-방향(phase/slab) 두껍게, 'x'는 x-방향 두껍게.")
    parser.add_argument('--max-sigma', type=float, default=2.0,
                        help="강도=1일 때 가우시안 PSF의 최대 sigma (픽셀 단위).")
    parser.add_argument('--max-down', type=int, default=4,
                        help="강도=1일 때 평균 다운샘플링 최대 배수(>=1).")
    parser.add_argument('--ksize', type=int, default=21,
                        help="가우시안 커널 한 변 크기(홀수 권장).")

    args = parser.parse_args()

    # 유효성 검사
    if args.pve_strength_random and args.pve_strength_fixed is not None:
        raise ValueError("`--pve-strength-random`와 `--pve-strength-fixed`는 동시에 사용할 수 없습니다.")
    if not (0.0 <= args.pve_strength_max <= 1.0):
        raise ValueError("`--pve-strength-max`는 0.0과 1.0 사이여야 합니다.")
    if args.pve_strength_fixed is not None and not (0.0 <= args.pve_strength_fixed <= 1.0):
        raise ValueError("`--pve-strength-fixed`는 0.0과 1.0 사이여야 합니다.")
    if args.max_down < 1:
        raise ValueError("`--max-down`는 1 이상이어야 합니다.")
    if args.ksize < 3 or args.ksize % 2 == 0:
        raise ValueError("`--ksize`는 3 이상의 홀수여야 합니다.")

    create_pve_artifacts(
        path_free=args.input,
        path_corrupted=args.output,
        pve_strength_max=args.pve_strength_max,
        pve_strength_fixed=args.pve_strength_fixed,
        pve_strength_random=args.pve_strength_random,
        axis=args.axis,
        max_sigma=args.max_sigma,
        max_down=args.max_down,
        ksize=args.ksize,
        save_original=args.save_original,
        original_output=args.original_output
    )


"""

max 

* 고정 강도 0.5로 PVE 적용:
python pve_sim.py -i ./free -o ./pve --pve-strength-fixed 0.5

* low strength
python generate_artifact/gen_partial_volume_artifact_hcp_tci_ver.py \
    --pve-strength-fixed 0.1 \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/partial_artifact_fixed_low
        
* mid strength
python generate_artifact/gen_partial_volume_artifact_hcp_tci_ver.py \
    --pve-strength-fixed 0.5 \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/partial_artifact_fixed_mid
        
* high strength
python generate_artifact/gen_partial_volume_artifact_hcp_tci_ver.py \
    --pve-strength-fixed 0.9 \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/partial_artifact_fixed_high

* 랜덤 강도(0.1~0.8)로 PVE 적용(축 y 쪽 두껍게):
python pve_sim.py -i ./free -o ./pve --pve-strength-random --pve-strength-max 0.8 --axis y

* 더 강한 퍼짐/voxel 혼합 허용(내부 상한 조정):
python pve_sim.py -i ./free -o ./pve --pve-strength-fixed 0.7 --max-sigma 3.0 --max-down 6

python generate_artifact/gen_partial_volume_artifact_hcp_tci_ver.py \
    --pve-strength-fixed 0.7 --max-sigma 3.0 --max-down 6 \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/outputs_translation_strong \

"""