import os
import cv2
import numpy as np
import argparse

def apply_motion_line(free_img, n, mode, tx_range, ty_range, rot_range, center):
    """한 k-space 라인 n에 대해 지정 모드의 모션을 적용한 임시 영상의 k-space 라인 리턴"""
    nY, nX = free_img.shape
    delta_x, delta_y, ang = 0.0, 0.0, 0.0

    if mode == 'translation':
        delta_x = np.random.uniform(-tx_range, tx_range)
        delta_y = np.random.uniform(-ty_range, ty_range)
        ang = 0.0
    elif mode == 'rotation':
        ang = np.random.uniform(-rot_range, rot_range)
        delta_x = 0.0
        delta_y = 0.0
    elif mode == 'a':  # translation + rotation
        delta_x = np.random.uniform(-tx_range, tx_range)
        delta_y = np.random.uniform(-ty_range, ty_range)
        ang = np.random.uniform(-rot_range, rot_range)
    else:
        pass  # no-op 확장 여지

    M = cv2.getRotationMatrix2D(center, ang, 1.0)
    M[0, 2] += delta_x
    M[1, 2] += delta_y

    tmp_img = cv2.warpAffine(free_img, M, (nX, nY), flags=cv2.INTER_LINEAR)
    tmp_k = np.fft.fftshift(np.fft.fft2(tmp_img))
    return tmp_k[n, :]

def save_mask_png(path, mask_bool):
    """bool 마스크를 PNG로 저장 (True=255 흰색, False=0 검정)"""
    img = (mask_bool.astype(np.uint8) * 255)
    cv2.imwrite(path, img)

def save_kmag_png(path, kspace):
    """k-space magnitude를 로그 스케일로 보기 좋게 PNG 저장"""
    mag = np.abs(kspace)
    mag = np.log1p(mag)  # log 스케일
    mag -= mag.min()
    mag /= (mag.max() + 1e-8)
    img = (mag * 255).astype(np.uint8)
    cv2.imwrite(path, img)

def process_one_image(
    file_path_in, file_path_out, mode,
    tx_range, ty_range, rot_range,
    keep_center_ratio=0.10,
    save_mask=False,
    dump_npy=False
):
    free_img = cv2.imread(file_path_in, cv2.IMREAD_GRAYSCALE)
    if free_img is None:
        print(f"Warning: Could not read image {file_path_in}. Skipping.")
        return

    free_img = free_img.astype(np.float32)
    nY, nX = free_img.shape

    # 원본 k-space
    free_k = np.fft.fftshift(np.fft.fft2(free_img))
    corrupted_k = np.zeros((nY, nX), dtype=np.complex64)

    center = (nX // 2, nY // 2)

    # 기본적으로 모든 라인을 모션으로 채움
    for n in range(nY):
        corrupted_k[n, :] = apply_motion_line(
            free_img, n, mode, tx_range, ty_range, rot_range, center
        )

    # 중심부 보존(원본으로 대체)
    lines = round(keep_center_ratio * nY)
    s = round((nY - lines) / 2)
    e = s + lines
    corrupted_k[s:e, :] = free_k[s:e, :]

    # --- 마스크 생성 ---
    # motion_mask: 모션 라인 True, 중심 보존 False
    motion_mask = np.ones((nY, nX), dtype=bool)
    motion_mask[s:e, :] = False

    # center_keep_mask: 중심 보존 라인 True
    center_keep_mask = np.zeros((nY, nX), dtype=bool)
    center_keep_mask[s:e, :] = True

    # source_mask: 최종적으로 corrupted_k가 모션으로 채워진 라인=1, 원본으로 남은 라인=0 (정수형으로도 유용)
    source_mask = np.zeros((nY, nX), dtype=np.uint8)
    source_mask[motion_mask] = 1
    source_mask[center_keep_mask] = 0

    # 역 FFT
    img_corrupted = np.real(np.fft.ifft2(np.fft.ifftshift(corrupted_k)))

    # 0-255 정규화
    min_val, max_val = float(np.min(img_corrupted)), float(np.max(img_corrupted))
    if max_val > min_val:
        img_normalized = (img_corrupted - min_val) / (max_val - min_val)
    else:
        img_normalized = np.zeros_like(img_corrupted)
    img_uint8 = (img_normalized * 255).astype(np.uint8)

    # 저장 디렉토리
    os.makedirs(os.path.dirname(file_path_out), exist_ok=True)
    base, _ = os.path.splitext(file_path_out)

    # 결과 이미지 저장
    cv2.imwrite(file_path_out, img_uint8)

    # 마스크/스펙트럼 저장 옵션
    if save_mask:
        # k-space magnitude
        save_kmag_png(base + "_free_k_mag.png", free_k)
        save_kmag_png(base + "_corrupted_k_mag.png", corrupted_k)
        # 마스크 PNG
        save_mask_png(base + "_motion_mask.png", motion_mask)
        save_mask_png(base + "_center_keep_mask.png", center_keep_mask)
        # source_mask는 정수(0/1)지만 PNG로도 저장
        cv2.imwrite(base + "_source_mask.png", (source_mask * 255))

    if dump_npy:
        np.save(base + "_free_k.npy", free_k)
        np.save(base + "_corrupted_k.npy", corrupted_k)
        np.save(base + "_motion_mask.npy", motion_mask)
        np.save(base + "_center_keep_mask.npy", center_keep_mask)
        np.save(base + "_source_mask.npy", source_mask)

def create_motion_artifacts(
    path_free, path_corrupted, mode,
    tx_range, ty_range, rot_range,
    keep_center_ratio=0.10,
    save_mask=False,
    dump_npy=False
):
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
            process_one_image(
                file_path_in, file_path_out, mode,
                tx_range, ty_range, rot_range,
                keep_center_ratio=keep_center_ratio,
                save_mask=save_mask,
                dump_npy=dump_npy
            )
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
            process_one_image(
                file_path_in, file_path_out, mode,
                tx_range, ty_range, rot_range,
                keep_center_ratio=keep_center_ratio,
                save_mask=save_mask,
                dump_npy=dump_npy
            )

    print("Processing complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="PNG 이미지에 인공적인 모션 아티팩트를 추가합니다 (translation-only / rotation-only / both)."
    )

    parser.add_argument('-i', '--input', type=str, required=True,
                        help="모션 없는 원본 이미지가 있는 입력 디렉토리 경로")
    parser.add_argument('-o', '--output', type=str, required=True,
                        help="모션이 추가된 이미지를 저장할 출력 디렉토리 경로")

    # 모드 선택: translation, rotation 또는 a(all)
    parser.add_argument('-m', '--mode', type=str, choices=['translation', 'rotation', 'a'], required=True,
                        help="모션 적용 모드: 'translation'(평행이동), 'rotation'(회전), 'a'(둘 다)")

    # 강도(범위) 옵션
    parser.add_argument('--tx-range', type=float, default=40.0,
                        help="translation 모드에서 x축 이동 최대 절대값(픽셀). default=40")
    parser.add_argument('--ty-range', type=float, default=20.0,
                        help="translation 모드에서 y축 이동 최대 절대값(픽셀). default=20")
    parser.add_argument('--rot-range', type=float, default=5.0,
                        help="rotation 모드에서 회전 각도 최대 절대값(도). default=5")

    # k-space 중심부 보존 비율(선 수 기준)
    parser.add_argument('--keep-center', type=float, default=0.10,
                        help="k-space 중심부 보존 비율(0~1). default=0.10")

    # 마스크/스펙트럼 저장 옵션
    parser.add_argument('--save-mask', action='store_true',
                        help="마스크 이미지와 k-space magnitude PNG를 함께 저장")
    parser.add_argument('--dump-npy', action='store_true',
                        help="k-space와 마스크를 .npy로도 저장")

    args = parser.parse_args()

    create_motion_artifacts(
        args.input,
        args.output,
        args.mode,
        tx_range=args.tx_range,
        ty_range=args.ty_range,
        rot_range=args.rot_range,
        keep_center_ratio=args.keep_center,
        save_mask=args.save_mask,
        dump_npy=args.dump_npy
    )

    
"""
python generate_artifact/gen_motion_artifact_hcp_tci_ver.py \
    --input dataset_preprocess/convert_nii_png \
    --output generate_artifact/gen_motion_artifact_hcp_tci_ver
    
translation-only 모드 예시:
python generate_artifact/gen_motion_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/outputs_translation_strong \
  -m translation \
  --tx-range 14 --ty-range 7

rotation-only 모드 예시:    
python generate_artifact/gen_motion_artifact_hcp_tci_ver.py \
  -i dataset_preprocess/convert_nii_png \
  -o generate_artifact/outputs_rotation_strong \
  -m rotation \
  --rot-range 2
  
translation + rotation 모드 예시: 
python generate_artifact/gen_motion_artifact_hcp_tci_ver.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/motion_artifact_hcp \
    -m a --tx-range 14 --ty-range 7 --rot-range 2
    
python generate_artifact/gen_motion_artifact_hcp_tci_ver.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/motion_artifact_mask \
    -m a --tx-range 14 --ty-range 7 --rot-range 2 \
    --save-mask
"""