

# 필요한 라이브러리를 import 합니다.
import argparse
from PIL import Image
import numpy as np

# 1. ArgumentParser 객체 생성
parser = argparse.ArgumentParser(description="TIFF 파일의 shape을 출력합니다.")

# 2. 프로그램이 받을 인자 추가
# 'filepath' 라는 이름의 인자를 추가합니다.
# 이 인자는 필수이며 (required=True), 어떤 역할을 하는지에 대한 도움말(help)을 추가합니다.
parser.add_argument('filepath', type=str, help='shape을 확인할 TIFF 파일의 경로')

# 3. 명령줄 인자 파싱
args = parser.parse_args()

# 4. 파싱한 인자 사용
try:
    # argparse를 통해 받은 파일 경로(args.filepath)를 사용하여 파일을 엽니다.
    img = Image.open(args.filepath)

    # 이미지를 numpy 배열로 변환합니다.
    img_array = np.array(img)

    # numpy 배열의 shape을 출력합니다.
    print(f"파일 '{args.filepath}'의 shape: {img_array.shape}")

except FileNotFoundError:
    print(f"에러: '{args.filepath}' 파일을 찾을 수 없습니다. 파일 경로를 확인하세요.")
except Exception as e:
    print(f"파일을 처리하는 중 에러가 발생했습니다: {e}")
    
    
"""
python dataset_preprocess/tiff_check.py data/brain/motion_corrupted_0.tiff

"""