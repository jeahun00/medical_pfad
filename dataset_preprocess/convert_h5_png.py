"""
FastMRI 데이터셋의 h5 파일을 PNG 이미지로 변환하는 스크립트입니다.
"""

import os
import argparse
import h5py
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image  # PIL 모듈 추가

def convert_h5_to_png(h5_path, output_dir):
    """
    FastMRI 데이터셋의 h5 파일을 읽어 각 슬라이스를 PNG 이미지로 변환하고 저장합니다.

    Args:
        h5_path (str): 입력 h5 파일의 경로.
        output_dir (str): 변환된 PNG 파일을 저장할 디렉토리 경로.
    """
    try:
        hf = h5py.File(h5_path, 'r')
    except IOError:
        print(f"오류: '{h5_path}' 파일을 열 수 없습니다. 파일 경로를 확인해주세요.")
        return

    # h5 파일에서 'kspace' 데이터를 읽어옵니다.
    if 'kspace' not in hf:
        print(f"오류: '{h5_path}' 파일에 'kspace' 데이터셋이 존재하지 않습니다.")
        hf.close()
        return
        
    kspace_data = hf['kspace'][:]
    hf.close()

    print(f"파일 로드 완료: {h5_path}")
    print(f"K-space 데이터 형태: {kspace_data.shape}")
    
    # 출력 디렉토리가 없으면 생성합니다.
    os.makedirs(output_dir, exist_ok=True)
    print(f"이미지를 저장할 폴더: {output_dir}")

    # 입력 경로를 분석하여 출력 파일 이름의 기반을 생성합니다.
    # 예: 'multicoil_train/file123.h5' -> 'multicoil_train_file123'
    try:
        # 경로 구분자를 표준화합니다.
        normalized_path = os.path.normpath(h5_path)
        # 경로를 디렉토리 부분과 파일 이름 부분으로 나눕니다.
        dir_path, file_name = os.path.split(normalized_path)
        # 디렉토리 경로에서 마지막 디렉토리 이름(예: multicoil_train)을 가져옵니다.
        parent_dir_name = os.path.basename(dir_path)
        # 파일 이름에서 확장자를 제거합니다.
        file_name_without_ext = os.path.splitext(file_name)[0]
        
        # 새로운 파일 이름 기반을 만듭니다.
        if parent_dir_name:
            base_output_filename = f"{parent_dir_name}_{file_name_without_ext}"
        else: # 상위 디렉토리가 없는 경우 (e.g. file123.h5)
            base_output_filename = file_name_without_ext
            
    except Exception as e:
        print(f"경로 분석 중 오류 발생: {e}. 기본 파일 이름을 사용합니다.")
        # 오류 발생 시 h5 파일 이름만 사용합니다.
        base_output_filename = os.path.splitext(os.path.basename(h5_path))[0]


    # 각 슬라이스에 대해 이미지 재구성 및 저장을 수행합니다.
    num_slices = kspace_data.shape[0]
    for i in range(num_slices):
        slice_kspace = kspace_data[i]

        # k-space 데이터를 이미지 공간으로 변환합니다 (IFFT).
        # 각 코일(channel)에 대해 2D 역 푸리에 변환을 적용합니다.
        image_space_coils = np.fft.ifft2(slice_kspace, axes=(-2, -1))
        
        # 보기 좋게 저주파수 성분이 중앙에 오도록 시프트합니다.
        image_space_coils = np.fft.fftshift(image_space_coils, axes=(-2, -1))

        # Root-Sum-of-Squares (RSS) 방식으로 여러 코일의 이미지를 하나로 합칩니다.
        # 각 코일 이미지의 절댓값의 제곱을 구한 후 모두 더하고, 제곱근을 취합니다.
        reconstructed_image = np.sqrt(np.sum(np.square(np.abs(image_space_coils)), axis=0))

        # 파일 이름을 지정합니다 (예: multicoil_train_file123_slice_0000.png).
        output_filename = f"{base_output_filename}_slice_{i:04d}.png"
        output_filepath = os.path.join(output_dir, output_filename)

        # 이미지 데이터를 0-1 범위로 명시적으로 정규화합니다.
        max_val = np.max(reconstructed_image)
        min_val = np.min(reconstructed_image)
        if max_val > min_val:
            normalized_image = (reconstructed_image - min_val) / (max_val - min_val)
        else:
            normalized_image = np.zeros_like(reconstructed_image)
            
        # 0-255 범위의 uint8로 변환합니다.
        image_uint8 = (normalized_image * 255).astype(np.uint8)
        
        # PIL을 사용하여 이미지를 저장합니다.
        im = Image.fromarray(image_uint8)
        im.save(output_filepath)

    print(f"총 {num_slices}개의 슬라이스가 성공적으로 PNG 파일로 변환되었습니다.")


def main():
    """
    커맨드 라인 인자를 파싱하고 변환 함수를 실행합니다.
    """
    parser = argparse.ArgumentParser(description="FastMRI 데이터셋의 h5 파일을 PNG 이미지로 변환하는 스크립트")
    
    parser.add_argument(
        '--input-path',
        type=str,
        required=True,
        help='입력 h5 파일의 전체 경로'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='출력 PNG 파일들을 저장할 폴더 경로'
    )
    
    args = parser.parse_args()
    
    convert_h5_to_png(args.input_path, args.output_dir)

if __name__ == '__main__':
    main()


    
"""
python dataset_preprocess/convert_h5_png.py \
    --input-path /code/code/datasets/FastMRI/Knee/multicoil_train/file1000159.h5 \
    --output-dir dataset_preprocess/convert_h5_png

python dataset_preprocess/convert_h5_png.py \
    --input-path /code/code/datasets/FastMRI/Knee/multicoil_test/file1001578.h5 \
    --output-dir dataset_preprocess/convert_h5_png
    
python dataset_preprocess/convert_h5_png.py \
    --input-path /code/code/datasets/FastMRI/Knee/singlecoil_train/file1001575.h5 \
    --output-dir dataset_preprocess/convert_h5_png

python dataset_preprocess/convert_h5_png.py \
    --input-path /code/code/datasets/FastMRI/Knee/singlecoil_test/file1002428.h5 \
    --output-dir dataset_preprocess/convert_h5_png

"""