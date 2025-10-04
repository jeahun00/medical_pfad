import os
import cv2
import numpy as np
import argparse

def apply_motion_line(free_img, n, mode, tx_range, ty_range, rot_range, center):
    """한 k-space 라인 n에 대해 지정 모드의 모션을 적용한 임시 영상의 k-space 라인 리턴"""
    nY, nX = free_img.shape
    # 매우 강한 모션을 '항상' 적용하도록 확률 조건 제거(원하면 확률 옵션화 가능)
    delta_x, delta_y, ang = 0.0, 0.0, 0.0

    if mode == 'translation':
        # 강한 평행이동만
        delta_x = np.random.uniform(-tx_range, tx_range)
        delta_y = np.random.uniform(-ty_range, ty_range)
        ang = 0.0
    elif mode == 'rotation':
        # 강한 회전만
        ang = np.random.uniform(-rot_range, rot_range)
        delta_x = 0.0
        delta_y = 0.0
    elif mode == 'a':
        # 평행이동과 회전 동시 적용
        delta_x = np.random.uniform(-tx_range, tx_range)
        delta_y = np.random.uniform(-ty_range, ty_range)
        ang = np.random.uniform(-rot_range, rot_range)
    else:
        # 확장을 고려해 'both' 등 다른 모드가 들어오면 안전하게 no-op
        pass

    M = cv2.getRotationMatrix2D(center, ang, 1.0)
    M[0, 2] += delta_x
    M[1, 2] += delta_y

    nX2, nY2 = nX, nY
    tmp_img = cv2.warpAffine(free_img, M, (nX2, nY2), flags=cv2.INTER_LINEAR)
    tmp_k = np.fft.fftshift(np.fft.fft2(tmp_img))
    return tmp_k[n, :]

def process_one_image(file_path_in, file_path_out, mode, tx_range, ty_range, rot_range, keep_center_ratio=0.10):
    free_img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
    if free_img is None:
        print(f"Warning: Could not read image {file_path_in}. Skipping.")
        return

    free_img = free_img.astype(np.float32)
    nY, nX = free_img.shape

    free_k = np.fft.fftshift(np.fft.fft2(free_img))
    corrupted_k = np.zeros((nY, nX), dtype=np.complex64)

    center = (nX // 2, nY // 2)

    for n in range(nY):
        corrupted_k[n, :] = apply_motion_line(
            free_img, n, mode, tx_range, ty_range, rot_range, center
        )

    # k-space 중심부 보존
    lines = round(keep_center_ratio * nY)
    s = round((nY - lines) / 2)
    e = s + lines
    corrupted_k[s:e, :] = free_k[s:e, :]

    # 역 FFT
    img_corrupted = np.real(np.fft.ifft2(np.fft.ifftshift(corrupted_k)))

    # 0-255 정규화
    min_val, max_val = float(np.min(img_corrupted)), float(np.max(img_corrupted))
    if max_val > min_val:
        img_normalized = (img_corrupted - min_val) / (max_val - min_val)
    else:
        img_normalized = np.zeros_like(img_corrupted)
    img_uint8 = (img_normalized * 255).astype(np.uint8)

    # 저장
    os.makedirs(os.path.dirname(file_path_out), exist_ok=True)
    cv2.imwrite(file_path_out, img_uint8)

def create_motion_artifacts(path_free, path_corrupted, mode, tx_range, ty_range, rot_range, keep_center_ratio=0.10):
    if not os.path.isdir(path_free):
        print(f"오류: 입력 경로 '{path_free}'를 찾을 수 없습니다.")
        return

    os.makedirs(path_corrupted, exist_ok=True)

    list_sub = [d for d in os.listdir(path_free) if os.path.isdir(os.path.join(path_free, d))]

    # 하위 폴더 없음: 입력 경로에 PNG들이 직접 있는 경우
    if not list_sub:
        print("서브젝트 폴더가 없습니다. 경로에서 직접 PNG 파일을 처리합니다.")
        list_slice = [f for f in os.listdir(path_free) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free, slice_name)
            file_path_out = os.path.join(path_corrupted, slice_name)
            process_one_image(file_path_in, file_path_out, mode, tx_range, ty_range, rot_range, keep_center_ratio)
        return

    # 서브젝트 폴더가 있는 경우
    for sub_name in list_sub:
        path_free_sub = os.path.join(path_free, sub_name)
        path_corrupted_sub = os.path.join(path_corrupted, sub_name)
        os.makedirs(path_corrupted_sub, exist_ok=True)

        print(f"Processing subject: {sub_name}")
        list_slice = [f for f in os.listdir(path_free_sub) if f.lower().endswith('.png')]

        for slice_name in list_slice:
            file_path_in = os.path.join(path_free_sub, slice_name)
            file_path_out = os.path.join(path_corrupted_sub, slice_name)
            process_one_image(file_path_in, file_path_out, mode, tx_range, ty_range, rot_range, keep_center_ratio)

    print("Processing complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PNG 이미지에 인공적인 모션 아티팩트를 추가합니다 (translation-only / rotation-only).")

    parser.add_argument('-i', '--input', type=str, required=True,
                        help="모션 없는 원본 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True,
                        help="모션이 추가된 이미지를 저장할 출력 디렉토리 경로")

    # 모드 선택: translation, rotation 또는 a(all)
    parser.add_argument('-m', '--mode', type=str, choices=['translation', 'rotation', 'a'], required=True,
                        help="모션 적용 모드: 'translation' (평행이동만), 'rotation' (회전만) 또는 'a' (평행이동과 회전 동시)")

    # 강도(범위) 옵션: 기본값은 '매우 강함' 수준으로 기존 대비 상향
    parser.add_argument('--tx-range', type=float, default=40.0,
                        help="translation 모드에서 x축 이동 최대 절대값(픽셀). default=40")
    parser.add_argument('--ty-range', type=float, default=20.0,
                        help="translation 모드에서 y축 이동 최대 절대값(픽셀). default=20")
    parser.add_argument('--rot-range', type=float, default=5.0,
                        help="rotation 모드에서 회전 각도 최대 절대값(도). default=5")

    # k-space 중심부 보존 비율(선 수 기준)
    parser.add_argument('--keep-center', type=float, default=0.10,
                        help="k-space 중심부 보존 비율(0~1). default=0.10")

    args = parser.parse_args()

    create_motion_artifacts(
        args.input,
        args.output,
        args.mode,
        tx_range=args.tx-range if hasattr(args, 'tx-range') else args.tx_range,  # 안전 처리
        ty_range=args.ty_range,
        rot_range=args.rot_range,
        keep_center_ratio=args.keep_center
    )

    
"""
python generate_artifact/gen_artifact_hcp_tci_ver.py \
    --input dataset_preprocess/convert_nii_png \
    --output generate_artifact/gen_artifact_hcp_tci_ver
    
translation-only 모드 예시:
python generate_artifact/gen_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/outputs_translation_strong \
  -m translation \
  --tx-range 14 --ty-range 7

rotation-only 모드 예시:    
python generate_artifact/gen_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/outputs_rotation_strong \
  -m rotation \
  --rot-range 2
  
translation + rotation 모드 예시: 
python generate_artifact/gen_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/outputs_both_strong \
  -m a \
  --tx-range 14 --ty-range 7 --rot-range 2
"""