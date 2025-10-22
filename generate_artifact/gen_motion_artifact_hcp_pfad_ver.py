import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2  # 이미지 저장을 위해 cv2 라이브러리 추가
import argparse  # argparse 라이브러리 추가
from scipy.ndimage import rotate
from scipy.fft import fft2, ifft2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def generate_artifacts(input_nii_path, output_png_path):
    """
    단일 NIfTI 파일에 모션 아티팩트를 합성하고 지정된 폴더에 PNG 슬라이스로 저장합니다.

    Args:
        input_nii_path (str): 입력 .nii.gz 파일의 경로
        output_png_path (str): PNG 파일들을 저장할 출력 폴더의 경로
    """
    # 출력 폴더 생성
    os.makedirs(output_png_path, exist_ok=True)

    # 파일 이름 추출 (확장자 제외)
    base_name = os.path.basename(input_nii_path).split('.nii.gz')[0]

    p_n = 0  # 누적 PSNR
    s_n = 0  # 누적 SSIM
    n = 0    # 처리된 슬라이스 개수

    size = 256
    # 처리할 슬라이스 번호 목록
    slices = list(range(160, 170)) + list(range(190, 200))

    print(f'Processing file: {base_name}')
    try:
        ori_data = sitk.GetArrayFromImage(sitk.ReadImage(input_nii_path))
    except Exception as e:
        print(f"Error reading file {input_nii_path}: {e}")
        return

    for c in slices:
        if c >= len(ori_data):
            continue
        if ori_data[c].max() == 0 and ori_data[c].min() == 0:
            continue
        
        image = ori_data[c]
        shape = image.shape[0]
        img_c = image[(shape - size) // 2:(shape + size) // 2, (shape - size) // 2:(shape + size) // 2]
        img_crop = (img_c - img_c.min()) / (img_c.max() - img_c.min())

        # Motion Corruption 로직
        # 이미지 크기 확인 및 출력
        print(f"Image crop shape: {img_crop.shape}")
        
        # 이미지를 정사각형으로 만들기 (더 작은 차원에 맞춤)
        min_dim = min(img_crop.shape)
        if img_crop.shape[0] > min_dim:
            # 높이가 더 크면 높이를 줄임
            start = (img_crop.shape[0] - min_dim) // 2
            img_crop = img_crop[start:start+min_dim, :]
        elif img_crop.shape[1] > min_dim:
            # 너비가 더 크면 너비를 줄임
            start = (img_crop.shape[1] - min_dim) // 2
            img_crop = img_crop[:, start:start+min_dim]
            
        print(f"Squared image shape: {img_crop.shape}")
        
        # 주파수 영역 설정 - 이미지 크기에 맞게 계산
        one = np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)) < np.pi / 10
        zero = np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)) > np.pi / 10
        ky = np.expand_dims(np.abs(np.fft.fftfreq(img_crop.shape[0], d=1 / np.pi)), axis=1)
        
        k_space_0 = fft2(img_crop)
        low_freq = np.zeros_like(k_space_0)
        low_freq[one, :] = k_space_0[one, :]

        rotation_angle = np.random.uniform(-2, 2)
        rotated_image = rotate(img_crop, rotation_angle, reshape=False)
        
        # 회전된 이미지의 크기 확인 및 출력
        print(f"Rotated image shape: {rotated_image.shape}")

        high_freq = np.zeros_like(k_space_0)
        k_space_1 = fft2(rotated_image)
        dert = np.expand_dims(np.random.uniform(-37, 37, size=k_space_1.shape[1]), axis=0).T

        k_space_1 *= np.exp(-1j * dert * ky)
        high_freq[zero, :] = k_space_1[zero, :]

        k_space_all = low_freq + high_freq
        modified_image = np.abs(ifft2(k_space_all))
        modified_image = modified_image.clip(0, 1)

        # PSNR 및 SSIM 계산
        psnr_value = peak_signal_noise_ratio(modified_image, img_crop, data_range=img_crop.max() - img_crop.min())
        ssim_value = structural_similarity(modified_image, img_crop, data_range=img_crop.max() - img_crop.min())
        p_n += psnr_value
        s_n += ssim_value
        n += 1
        
        print(f'Slice {c} -> PSNR: {psnr_value:.2f}, SSIM: {ssim_value:.4f}')

        # 원본 이미지 저장
        original_image_uint8 = (img_crop * 255).astype(np.uint8)
        original_filename = os.path.join(output_png_path, f'{base_name}_slice_{c}_original.png')
        cv2.imwrite(original_filename, original_image_uint8)

        # 모션 아티팩트가 적용된 이미지 저장
        modified_image_uint8 = (modified_image * 255).astype(np.uint8)
        output_filename = os.path.join(output_png_path, f'{base_name}_slice_{c}_corrupted.png')
        cv2.imwrite(output_filename, modified_image_uint8)

    if n > 0:
        print(f'\nProcessing complete for {n} slices.')
        print(f'Average PSNR: {p_n / n:.2f}')
        print(f'Average SSIM: {s_n / n:.4f}')
    else:
        print('No slices were processed.')

if __name__ == '__main__':
    # 1. ArgumentParser 객체 생성
    parser = argparse.ArgumentParser(description="Synthesize motion artifacts on a NIfTI file and save slices as PNGs.")
    
    # 2. 인자 정의
    parser.add_argument('-i', '--input', type=str, required=True,
                        help="Path to the input single .nii.gz file.")
    parser.add_argument('-o', '--output', type=str, required=True,
                        help="Path to the output directory for PNG files.")
    
    # 3. 커맨드 라인 인자 파싱
    args = parser.parse_args()
    
    # 4. 파싱된 인자를 사용하여 메인 함수 호출
    generate_artifacts(args.input, args.output)
    
    
    
"""
python generate_artifact/gen_motion_artifact_hcp_pfad_ver.py \
    --input /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore_brain.nii.gz \
    --output generate_artifact/gen_motion_artifact_hcp_pfad_ver

python generate_artifact/gen_motion_artifact_hcp_pfad_ver.py \
    --input /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore.nii.gz \
    --output generate_artifact/gen_motion_artifact_hcp_pfad_ver
"""
