import numpy as np
from PIL import Image
import os
import argparse # argparse 라이브러리 임포트

def convert_png_to_npy(png_path, npy_path):
    """
    PNG 이미지 파일을 NumPy 배열(.npy) 파일로 변환합니다.

    Args:
        png_path (str): 입력 PNG 파일의 경로.
        npy_path (str): 저장할 NPY 파일의 경로.
    """
    # 1. 파일 존재 여부 확인
    if not os.path.exists(png_path):
        print(f"오류: 파일이 존재하지 않습니다 - {png_path}")
        return

    try:
        # 2. Pillow 라이브러리를 사용하여 이미지 열기
        img = Image.open(png_path)

        # 3. 이미지를 NumPy 배열로 변환
        img_array = np.array(img)

        # 4. NumPy 배열을 .npy 파일로 저장
        np.save(npy_path, img_array)

        print(f"✅ 성공: '{png_path}' 파일이 '{npy_path}' 파일로 변환되었습니다.")
        print(f"   - 변환된 배열의 형태(shape): {img_array.shape}")
        print(f"   - 변환된 배열의 데이터 타입(dtype): {img_array.dtype}")

    except Exception as e:
        print(f"오류가 발생했습니다: {e}")

# --- 메인 실행 부분 ---
if __name__ == "__main__":
    # 1. ArgumentParser 객체 생성
    parser = argparse.ArgumentParser(description="Convert a PNG image file to a NumPy .npy file.")

    # 2. 커맨드 라인 인수 정의
    #    - 입력 파일 (필수 위치 인수)
    parser.add_argument("input", type=str, help="Path to the input PNG file.")
    
    #    - 출력 파일 (선택적 옵션 인수)
    parser.add_argument("-o", "--output", type=str, help="Path for the output .npy file. (Optional)")

    # 3. 커맨드 라인 인수 파싱
    args = parser.parse_args()

    # 4. 입력/출력 경로 설정
    input_png_path = args.input
    
    # 출력 경로가 지정되지 않은 경우, 입력 경로를 기반으로 자동 생성
    if args.output:
        output_npy_path = args.output
    else:
        # 파일명에서 확장자를 제거하고 .npy를 붙임
        base_name = os.path.splitext(input_png_path)[0]
        output_npy_path = base_name + ".npy"

    # 5. 변환 함수 호출
    convert_png_to_npy(input_png_path, output_npy_path)
    
    
"""
python dataset_preprocess/png_to_npy.py \
    dataset_preprocess/convert_nii_png/100206_100206_3T_T2w_SPC1_slice_207.png \
    -o dataset_preprocess/png_to_npy/100206_100206_3T_T2w_SPC1_slice_207.npy


"""