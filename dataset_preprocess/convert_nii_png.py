"""
NIfTI (.nii 또는 .nii.gz) 파일을 PNG 이미지 시리즈로 변환하는 스크립트입니다.
"""

import os
import argparse
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

def convert_nii_to_png(nifti_path, output_dir):
    """
    하나의 NIfTI 파일을 여러 개의 PNG 슬라이스로 변환합니다.
    파일 이름에 서브젝트 ID와 원본 파일명을 포함합니다.
    """
    # 입력 파일이 존재하는지 확인
    if not os.path.exists(nifti_path):
        print(f"오류: 입력 파일 '{nifti_path}'를 찾을 수 없습니다.")
        return

    print(f"변환 시작: {nifti_path}")

    # --- 1. 경로 파싱으로 서브젝트 ID와 파일 이름 추출 ---
    try:
        base_name_with_ext = os.path.basename(nifti_path)
        base_filename = base_name_with_ext.replace('.nii.gz', '').replace('.nii', '')
        
        path_parts = nifti_path.split(os.sep)
        # 'HCP_1200_subject' 다음 디렉토리를 서브젝트 ID로 간주
        subject_id_index = path_parts.index('HCP_1200_subject') + 1
        subject_id = path_parts[subject_id_index]
        
        print(f"  - 서브젝트 ID: {subject_id}")
        print(f"  - 기본 파일 이름: {base_filename}")
        
    except (ValueError, IndexError):
        print("경고: 경로 구조가 예상과 달라 서브젝트 ID를 자동 추출하지 못했습니다.")
        subject_id = 'unknown_subject'
        base_filename = os.path.basename(nifti_path).replace('.nii.gz', '').replace('.nii', '')

    # --- 2. NIfTI 파일 로드 및 변환 ---
    os.makedirs(output_dir, exist_ok=True)

    img = nib.load(nifti_path)
    img_data = img.get_fdata()

    num_slices = img_data.shape[2]
    if num_slices == 0:
        print("오류: 이미지 데이터에 슬라이스가 없습니다.")
        return

    for i in range(num_slices):
        slice_data = img_data[:, :, i]
        slice_data = np.rot90(slice_data)
        
        if np.max(slice_data) == 0:
            continue
            
        slice_data = (slice_data - np.min(slice_data)) / (np.max(slice_data) - np.min(slice_data))
        slice_data = (slice_data * 255).astype(np.uint8)
        
        # --- 3. 출력 파일 이름 생성 및 저장 ---
        output_filename = f"{subject_id}_{base_filename}_slice_{i:03d}.png"
        full_output_path = os.path.join(output_dir, output_filename)
        
        plt.imsave(full_output_path, slice_data, cmap='gray')

    print(f"변환 완료! 총 {num_slices}개의 슬라이스가 '{output_dir}' 폴더에 성공적으로 저장되었습니다.")

def main():
    # 명령줄 인자 파서 설정
    parser = argparse.ArgumentParser(
        description="Convert a NIfTI file to a series of PNG images.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help="Path to the input NIfTI file (.nii or .nii.gz)."
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help="Path to the directory where PNG files will be saved."
    )
    
    # 인자 파싱
    args = parser.parse_args()
    
    # 변환 함수 호출
    convert_nii_to_png(args.input, args.output)


# 메인 함수 실행
if __name__ == "__main__":
    main()
    
    
"""
python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc.nii.gz \
    -o dataset_preprocess/convert_nii_png
    
python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore_brain.nii.gz \
    -o dataset_preprocess/convert_nii_png
    
python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore.nii.gz \
    -o dataset_preprocess/convert_nii_png

python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T1w_acpc_dc.nii.gz \
    -o dataset_preprocess/convert_nii_png
    
python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T1w_acpc_dc_restore_brain.nii.gz \
    -o dataset_preprocess/convert_nii_png
    
python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/T1w/T1w_acpc_dc_restore.nii.gz \
    -o dataset_preprocess/convert_nii_png


    
===============================================================================================

python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/unprocessed/3T/T1w_MPR1/100206_3T_T1w_MPR1.nii.gz \
    -o dataset_preprocess/convert_nii_png

python dataset_preprocess/convert_nii_png.py \
    -i /code/code/datasets/HCP_1200_subject/100206/unprocessed/3T/T2w_SPC1/100206_3T_T2w_SPC1.nii.gz \
    -o dataset_preprocess/convert_nii_png
    
"""